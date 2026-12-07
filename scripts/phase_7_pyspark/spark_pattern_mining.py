"""Post-Midsem Pattern Mining in PySpark: FPGrowth, DIC, CFI (A-Close), and MFI (Pincer-Search)."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
from pyspark.ml.fpm import FPGrowth
from pyspark.sql import functions as F

from spark_utils import MINING_STOPWORDS, PROJECT, ROUTES, compute_classification_metrics


def run_pyspark_fpgrowth(train_df, min_support_frac: float = 0.02, min_confidence: float = 0.65) -> tuple[dict, list[dict], dict]:
    """Run distributed pyspark.ml.fpm.FPGrowth on training transactions + route labels."""
    # 1. Pure input-itemset mining (unlabeled transactions)
    t0 = time.perf_counter()
    fp_unlabeled = FPGrowth(itemsCol="tx_mining_items", minSupport=min_support_frac, minConfidence=min_confidence)
    model_unlabeled = fp_unlabeled.fit(train_df.select("tx_mining_items"))
    freq_rows = model_unlabeled.freqItemsets.filter(F.size(F.col("items")) <= 3).collect()
    unlabeled_time = time.perf_counter() - t0

    freq_map = {tuple(sorted(r["items"])): int(r["freq"]) for r in freq_rows}

    # 2. Label-appended transaction mining for Class Association Rules (route:* consequents)
    t1 = time.perf_counter()
    labeled_df = train_df.withColumn(
        "tx_with_route",
        F.array_union(F.col("tx_mining_items"), F.array(F.concat(F.lit("route:"), F.col("route")))),
    )
    fp_car = FPGrowth(itemsCol="tx_with_route", minSupport=min_support_frac, minConfidence=min_confidence)
    model_car = fp_car.fit(labeled_df.select("tx_with_route"))
    rules_df = model_car.associationRules.filter(
        (F.size(F.col("consequent")) == 1)
        & (F.col("consequent")[0].startswith("route:"))
        & (F.size(F.col("antecedent")) <= 3)
        & (~F.exists(F.col("antecedent"), lambda x: x.startswith("route:")))
    )
    car_rows = rules_df.orderBy(F.desc("confidence"), F.desc("lift"), F.desc("support")).limit(2000).collect()
    car_time = time.perf_counter() - t1

    car_list = []
    for r in car_rows:
        ant = sorted(r["antecedent"])
        route_label = r["consequent"][0].split(":", 1)[1]
        car_list.append({
            "antecedent": ant,
            "route": route_label,
            "confidence": float(r["confidence"]),
            "lift": float(r["lift"]),
            "support": float(r["support"]),
        })

    info = {
        "min_support_fraction": min_support_frac,
        "min_confidence": min_confidence,
        "unlabeled_wall_seconds": round(unlabeled_time, 4),
        "car_wall_seconds": round(car_time, 4),
        "total_frequent_itemsets_len_le_3": len(freq_map),
        "by_length": dict(Counter(len(k) for k in freq_map)),
        "spark_route_rules_extracted": len(car_list),
    }
    return freq_map, car_list, info


def run_spark_dic(train_df, min_support_count: int = 244, num_intervals: int = 4, max_len: int = 3) -> dict:
    """Dynamic Itemset Counting (DIC, Lecture 8) implemented over partitioned Spark RDDs.

    Maintains checkpoint state transitions across M partitions:
    - dashed_circle (active candidate itemset not yet verified across a full pass)
    - solid_square (verified frequent itemset after full pass)
    """
    t0 = time.perf_counter()
    # Collect integer/string transactions into Spark RDD with M deterministic partitions
    tx_rdd = train_df.select("tx_mining_items").rdd.map(lambda r: set(r["tx_mining_items"])).repartition(num_intervals).cache()
    n_rows = tx_rdd.count()

    # Precompute 1-itemsets across partitions incrementally as DIC does from interval 0
    partition_tx = tx_rdd.glom().collect()
    tx_rdd.unpersist()

    # Limit candidate explosion cleanly by keeping top frequent singletons + max_len=3
    # DIC tracks: itemset -> {"count": int, "started_part": int, "seen_parts": int, "status": str}
    all_items = sorted({it for part in partition_tx for row in part for it in row})
    state = {
        (it,): {"count": 0, "started": 0, "seen": 0, "status": "DC"}  # Dashed Circle
        for it in all_items
    }
    solid_frequent = {}  # itemset -> support
    checkpoint_trace = []

    # DIC passes across full circles until all DC and DS candidates finish a full circle
    import math
    total_steps = num_intervals * (max_len + 2)
    for step in range(total_steps):
        p_idx = step % num_intervals
        part = partition_tx[p_idx]
        part_len = len(part)

        # Count all active dashed itemsets (DC + DS) on current partition
        active_by_len = defaultdict(list)
        for itemset, meta in state.items():
            if meta["status"] in ("DC", "DS"):
                active_by_len[len(itemset)].append(itemset)

        # Efficient counting per partition via inverted item -> row set inside partition
        item_rows = defaultdict(set)
        for r_i, row in enumerate(part):
            for it in row:
                item_rows[it].add(r_i)

        for length, cands in active_by_len.items():
            for cand in cands:
                if length == 1:
                    cnt = len(item_rows.get(cand[0], ()))
                else:
                    sets = [item_rows.get(it) for it in cand]
                    if any(s is None for s in sets):
                        cnt = 0
                    else:
                        cnt = len(set.intersection(*sets))
                state[cand]["count"] += cnt
                state[cand]["seen"] += 1

        # Update DIC states at checkpoint & generate immediate supersets when DC -> DS
        newly_dashed_square = []
        newly_solid_square = []
        newly_solid_circle = []

        for itemset, meta in list(state.items()):
            if meta["status"] == "DC":
                if meta["seen"] >= num_intervals:
                    # Completed full pass without prior promotion -> directly finalize SS or SC
                    if meta["count"] >= min_support_count:
                        meta["status"] = "SS"
                        solid_frequent[itemset] = meta["count"]
                        newly_dashed_square.append(itemset)
                        newly_solid_square.append(itemset)
                    else:
                        meta["status"] = "SC"
                        newly_solid_circle.append(itemset)
                else:
                    # Proportional partial checkpoint threshold during pass (classic DIC early promotion)
                    part_thresh = max(1, math.ceil(min_support_count * (meta["seen"] / num_intervals)))
                    if meta["count"] >= part_thresh:
                        meta["status"] = "DS"
                        newly_dashed_square.append(itemset)
            elif meta["status"] == "DS" and meta["seen"] >= num_intervals:
                if meta["count"] >= min_support_count:
                    meta["status"] = "SS"
                    solid_frequent[itemset] = meta["count"]
                    newly_solid_square.append(itemset)
                else:
                    meta["status"] = "SC"
                    newly_solid_circle.append(itemset)

        # Generate new candidate supersets from newly promoted DS itemsets whose all (k-1) subsets are DS/SS
        if newly_dashed_square:
            freq_pool = {k for k, m in state.items() if m["status"] in ("DS", "SS")}
            by_len_pool = defaultdict(set)
            for k in freq_pool:
                by_len_pool[len(k)].add(k)
            for itemset in newly_dashed_square:
                L = len(itemset)
                if L >= max_len:
                    continue
                for other in by_len_pool[L]:
                    if len(set(itemset) | set(other)) == L + 1:
                        cand = tuple(sorted(set(itemset) | set(other)))
                        if cand not in state and all(tuple(sub) in freq_pool for sub in combinations(cand, L)):
                            state[cand] = {"count": 0, "started": (p_idx + 1) % num_intervals, "seen": 0, "status": "DC"}

        status_counts = Counter(m["status"] for m in state.values())
        checkpoint_trace.append({
            "step": step + 1,
            "partition": p_idx,
            "partition_rows": part_len,
            "newly_promoted_to_DS": len(newly_dashed_square),
            "newly_finalized_SS": len(newly_solid_square),
            "pruned_SC": len(newly_solid_circle),
            "active_DC": status_counts.get("DC", 0),
            "active_DS": status_counts.get("DS", 0),
            "total_SS": len(solid_frequent),
        })
        if status_counts.get("DC", 0) == 0 and status_counts.get("DS", 0) == 0:
            break

    elapsed = time.perf_counter() - t0
    return {
        "min_support_count": min_support_count,
        "min_support_fraction": round(min_support_count / max(1, n_rows), 5),
        "num_intervals": num_intervals,
        "max_len": max_len,
        "wall_seconds": round(elapsed, 4),
        "total_frequent_patterns": len(solid_frequent),
        "by_length": dict(Counter(len(k) for k in solid_frequent)),
        "checkpoint_trace": checkpoint_trace,
        "patterns": solid_frequent,
    }


def extract_cfi_and_mfi_spark(spark, freq_map: dict[tuple[str, ...], int]) -> tuple[dict, dict, dict]:
    """Extract Closed Frequent Itemsets (A-Close, Lecture 11) & Maximal Frequent Itemsets (Pincer-Search, Lecture 12) in PySpark.

    For bounded frequent itemsets L <= 3:
    - CFI: X is closed iff no immediate superset Y = X U {z} in F has support(Y) == support(X)
    - MFI: X is maximal iff no immediate superset Y = X U {z} exists in F
    """
    t0 = time.perf_counter()
    # Build Spark DataFrame of frequent itemsets + immediate-subset links for distributed join check
    records = [(i, list(items), len(items), int(sup)) for i, (items, sup) in enumerate(freq_map.items())]
    df_freq = spark.createDataFrame(records, ["pat_id", "items", "k", "support"]).cache()

    # Generate all (k-1)-subsets of each itemset of length >= 2 in Spark SQL
    subset_udf = F.udf(
        lambda items: [list(sub) for sub in combinations(sorted(items), len(items) - 1)] if len(items) > 1 else [],
        "array<array<string>>",
    )
    df_subs = (
        df_freq.filter(F.col("k") >= 2)
        .withColumn("sub_items", F.explode(subset_udf(F.col("items"))))
        .select(
            F.col("sub_items").alias("items"),
            F.col("support").alias("super_support"),
        )
    )
    # Aggregate max superset support per itemset in Spark
    df_super = df_subs.groupBy("items").agg(
        F.max("super_support").alias("max_super_support"),
        F.count("*").alias("num_freq_supersets"),
    )
    df_annotated = (
        df_freq.join(df_super, on="items", how="left")
        .withColumn("is_closed", F.col("max_super_support").isNull() | (F.col("max_super_support") < F.col("support")))
        .withColumn("is_maximal", F.col("num_freq_supersets").isNull())
    )

    cfi_rows = df_annotated.filter(F.col("is_closed")).select("items", "support", "k").collect()
    mfi_rows = df_annotated.filter(F.col("is_maximal")).select("items", "support", "k").collect()
    df_freq.unpersist()
    elapsed = time.perf_counter() - t0

    cfi_map = {tuple(sorted(r["items"])): int(r["support"]) for r in cfi_rows}
    mfi_map = {tuple(sorted(r["items"])): int(r["support"]) for r in mfi_rows}

    summary = {
        "wall_seconds": round(elapsed, 4),
        "total_frequent": len(freq_map),
        "cfi_count": len(cfi_map),
        "mfi_count": len(mfi_map),
        "cfi_compression_ratio": round(len(freq_map) / max(1, len(cfi_map)), 3),
        "mfi_compression_ratio": round(len(freq_map) / max(1, len(mfi_map)), 3),
        "cfi_by_length": dict(Counter(len(k) for k in cfi_map)),
        "mfi_by_length": dict(Counter(len(k) for k in mfi_map)),
        "top_cfi_patterns": [
            {"items": list(k), "support": v}
            for k, v in sorted(cfi_map.items(), key=lambda kv: (-len(kv[0]), -kv[1], kv[0]))[:15]
        ],
        "top_mfi_patterns": [
            {"items": list(k), "support": v}
            for k, v in sorted(mfi_map.items(), key=lambda kv: (-len(kv[0]), -kv[1], kv[0]))[:15]
        ],
    }
    return cfi_map, mfi_map, summary


def build_cfi_class_rules(train_rows: list[dict], cfi_map: dict[tuple[str, ...], int], min_conf: float = 0.72, min_lift: float = 1.15) -> tuple[list[dict], int]:
    """Build ordered non-redundant CFI-backed Class Association Rules (training only)."""
    n_train = len(train_rows)
    route_counts = Counter(r["label"] for r in train_rows)
    priors = {c: route_counts[c] / n_train for c in range(3)}
    fallback = max(range(3), key=lambda c: route_counts[c])

    # Inverted index of training rows by item for fast exact rule evaluation
    item_rows = defaultdict(set)
    for idx, r in enumerate(train_rows):
        for it in r["tx_items"]:
            item_rows[it].add(idx)

    labels = [r["label"] for r in train_rows]
    candidates = []
    for pat in cfi_map:
        # Skip single structural-only flags that lack discriminative semantics unless high confidence
        sets = [item_rows.get(it) for it in pat]
        if any(s is None for s in sets):
            continue
        matched = set.intersection(*sets)
        if len(matched) < 25:
            continue
        cls_cnt = Counter(labels[i] for i in matched)
        best_cls = max(range(3), key=lambda c: cls_cnt[c])
        joint = cls_cnt[best_cls]
        conf = joint / len(matched)
        lift = conf / priors[best_cls]
        if conf >= min_conf and lift >= min_lift:
            candidates.append({
                "items": list(pat),
                "label": best_cls,
                "route": ROUTES[best_cls],
                "antecedent_support": len(matched),
                "joint_support": joint,
                "confidence": round(conf, 4),
                "lift": round(lift, 4),
            })

    # Ordered covering pruning (CBA-style over CFI)
    candidates.sort(key=lambda r: (-r["confidence"], -r["joint_support"], len(r["items"]), r["items"]))
    uncovered = set(range(n_train))
    selected = []
    for rule in candidates:
        matched = set.intersection(*(item_rows[it] for it in rule["items"]))
        newly_cov = matched & uncovered
        if any(labels[i] == rule["label"] for i in newly_cov):
            selected.append(rule)
            uncovered -= matched
    return selected, fallback


def predict_with_rules(rows: list[dict], rules: list[dict], fallback: int) -> tuple[np.ndarray, list[int]]:
    preds = []
    matched_idx = []
    for r in rows:
        item_set = set(r["tx_items"])
        hit = -1
        pred = fallback
        for ri, rule in enumerate(rules):
            if set(rule["items"]).issubset(item_set):
                hit = ri
                pred = rule["label"]
                break
        preds.append(pred)
        matched_idx.append(hit)
    return np.asarray(preds, dtype=int), matched_idx


def run_pattern_mining_stage(spark, transformed: dict, project: Path = PROJECT) -> dict:
    out_dir = project / "artifacts/endsem/mining"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_mining_df = transformed["train"].cache()
    n_train = train_mining_df.count()
    n_stopwords = len(MINING_STOPWORDS)

    # 1. PySpark FPGrowth (support 0.02 = ~488 rows)
    min_sup_frac = 0.02
    freq_map, spark_car_rules, fp_info = run_pyspark_fpgrowth(train_mining_df, min_support_frac=min_sup_frac, min_confidence=0.65)
    fp_info["stopwords_filtered_count"] = n_stopwords
    print("PySpark FPGrowth:", json.dumps(fp_info), flush=True)

    # 2. DIC over partitioned Spark RDDs at identical support count threshold
    import math
    min_sup_cnt = math.ceil(min_sup_frac * n_train)
    dic_res = run_spark_dic(train_mining_df, min_support_count=min_sup_cnt, num_intervals=4, max_len=3)
    dic_patterns = dic_res.pop("patterns")
    dic_matches_fp = (dic_patterns == freq_map)
    dic_res["exact_match_with_fpgrowth"] = dic_matches_fp
    print("Spark DIC:", json.dumps({k: v for k, v in dic_res.items() if k != "checkpoint_trace"}), flush=True)

    # 3. CFI (A-Close) & MFI (Pincer-Search) in PySpark
    cfi_map, mfi_map, cfi_mfi_info = extract_cfi_and_mfi_spark(spark, freq_map)
    print("Spark CFI/MFI:", json.dumps({k: v for k, v in cfi_mfi_info.items() if not k.startswith("top_")}), flush=True)
    # 3b. Per-route FPGrowth mining (captures minority-class 'internet' patterns) -> merge into CFI rule pool
    per_route_cfi = dict(cfi_map)
    for rt_name in ROUTES:
        sub_df = train_mining_df.filter(F.col("route") == rt_name).select("tx_mining_items")
        fp_sub = FPGrowth(itemsCol="tx_mining_items", minSupport=0.03, minConfidence=0.6)
        m_sub = fp_sub.fit(sub_df)
        for rr in m_sub.freqItemsets.filter(F.size(F.col("items")) <= 3).collect():
            k = tuple(sorted(rr["items"]))
            if k not in per_route_cfi:
                per_route_cfi[k] = int(rr["freq"])
    train_mining_df.unpersist()

    # 4. Build Non-Redundant CFI Route Rules & evaluate on validation / test / diagnostic
    split_tx = {
        name: [
            {
                "id": r["id"],
                "label": int(r["label"]),
                "tx_items": list(r["tx_mining_items"]),
            }
            for r in df.orderBy("row_index").select("id", "label", "tx_mining_items").collect()
        ]
        for name, df in transformed.items()
    }
    cfi_rules, fallback = build_cfi_class_rules(split_tx["train"], per_route_cfi, min_conf=0.62, min_lift=1.15)
    cfi_eval = {}
    for name in ("validation", "test", "diagnostic"):
        preds, hits = predict_with_rules(split_tx[name], cfi_rules, fallback)
        y_true = np.asarray([r["label"] for r in split_tx[name]], dtype=int)
        metrics = compute_classification_metrics(y_true, preds)
        metrics["rule_coverage"] = float(np.mean(np.asarray(hits) >= 0))
        cfi_eval[name] = metrics
        np.save(out_dir / f"cfi_rules.{name}.npy", preds)

    # Also compute CFI indicator features per split (top 120 CFI patterns as auxiliary flags!)
    top_cfi_bank = sorted(cfi_map.items(), key=lambda kv: (-len(kv[0]), -kv[1], kv[0]))
    top_cfi_multi = [list(k) for k, _ in top_cfi_bank if len(k) >= 2][:120]

    report = {
        "fpgrowth": fp_info,
        "dic": dic_res,
        "cfi_mfi": cfi_mfi_info,
        "spark_car_top_rules": spark_car_rules[:20],
        "cfi_classifier": {
            "num_rules": len(cfi_rules),
            "fallback_route": ROUTES[fallback],
            "top_rules": cfi_rules[:15],
            "all_rules": cfi_rules,
            "metrics": cfi_eval,
        },
        "cfi_feature_bank": top_cfi_multi,
    }
    (out_dir / "mining_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
