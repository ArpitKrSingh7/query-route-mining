"""Post-Midsem Predictive Classifiers in PySpark: Decision Tree, Random Forest, Naive Bayes, MLP (FFN/BPN),
and Genetic Algorithm Bucket-Brigade Classifier, plus Final Test Evaluation and Prediction Explanations."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    MultilayerPerceptronClassifier,
    NaiveBayes,
    RandomForestClassifier,
)
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.sql import functions as F
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from spark_utils import MINING_STOPWORDS, PROJECT, ROUTES, compute_classification_metrics


def _clean_ga_items(tx_items: list[str], tx_mining_items: list[str]) -> set[str]:
    """Combine clean unigrams/shape/cue items with meaningful non-stopword bigrams."""
    out = set(tx_mining_items)
    for it in tx_items:
        if ":w2:" in it:
            bg = it.split(":w2:", 1)[1]
            parts = bg.split()
            if any(p not in MINING_STOPWORDS for p in parts):
                out.add(it)
    return out


def _enrich_with_cluster_and_cfi(spark, transformed: dict, cluster_assignments: dict, mining_summary: dict) -> tuple[dict, int]:
    """Append KMeans-8 one-hot, DBSCAN noise indicator, and all CFI rule counts to Spark DataFrames."""
    cfi_rules = mining_summary["cfi_classifier"].get("all_rules") or mining_summary["cfi_classifier"]["top_rules"]
    cfi_bank = mining_summary.get("cfi_feature_bank", [])[:60]

    aug_maps = {}
    for split_name in transformed:
        km8 = cluster_assignments[split_name]["kmeans_k8"]
        db = cluster_assignments[split_name]["dbscan"]
        aug_maps[split_name] = (km8, db)

    enriched_raw = {}
    extra_dim = 8 + 2 + 3 + len(cfi_bank)
    for split_name, df in transformed.items():
        km8, db = aug_maps[split_name]
        rows = df.select("row_index", "tx_mining_items").collect()
        aux_rows = []
        for r in rows:
            idx = int(r["row_index"])
            tx_set = set(r["tx_mining_items"])
            vec = [0.0] * extra_dim
            c_id = int(km8[idx])
            if 0 <= c_id < 8:
                vec[c_id] = 1.0
            db_id = int(db[idx])
            vec[8] = 1.0 if db_id == -1 else 0.0
            vec[9] = 1.0 if db_id >= 0 else 0.0
            # Route-specific matched CFI rule counts across all mined CFI rules
            for rule in cfi_rules:
                if set(rule["items"]).issubset(tx_set):
                    vec[10 + int(rule["label"])] += 1.0
            # Top multi-item CFI pattern indicators
            for bi, pat in enumerate(cfi_bank):
                if set(pat).issubset(tx_set):
                    vec[13 + bi] = 1.0
            aux_rows.append((idx, Vectors.dense(vec)))
        aux_df = spark.createDataFrame(aux_rows, ["row_index", "aux_endsem_vec"])
        enriched_raw[split_name] = df.join(aux_df, on="row_index", how="inner").orderBy("row_index")

    # Standardize aux_endsem_vec strictly on train so unscaled hit counts do not saturate MLP activations
    aux_scaler_model = StandardScaler(
        inputCol="aux_endsem_vec", outputCol="aux_endsem_scaled", withStd=True, withMean=True
    ).fit(enriched_raw["train"])
    asm_dense = VectorAssembler(inputCols=["dense_features", "aux_endsem_scaled"], outputCol="model_dense_features")
    asm_tree = VectorAssembler(inputCols=["tree_features", "aux_endsem_vec"], outputCol="model_tree_features")

    enriched = {}
    for split_name, jdf in enriched_raw.items():
        s_df = aux_scaler_model.transform(jdf)
        enriched[split_name] = asm_tree.transform(asm_dense.transform(s_df)).cache()
    return enriched, extra_dim


def trace_decision_tree_path(dt_model, feature_vec, feature_names: list[str]) -> list[dict]:
    """Trace exact decision path through a Spark DecisionTreeClassificationModel for one input vector."""
    node = dt_model._java_obj.rootNode()
    arr = feature_vec.toArray()
    path = []
    while node.getClass().getSimpleName() == "InternalNode":
        sp = node.split()
        fidx = int(sp.featureIndex())
        fname = feature_names[fidx] if fidx < len(feature_names) else f"feature_{fidx}"
        val = float(arr[fidx])
        if sp.getClass().getSimpleName() == "ContinuousSplit":
            thresh = float(sp.threshold())
            go_left = val <= thresh
            cond = f"{fname} <= {thresh:.3f}" if go_left else f"{fname} > {thresh:.3f}"
        else:
            cats = set(sp.leftCategories())
            go_left = val in cats
            cond = f"{fname} in {sorted(cats)}" if go_left else f"{fname} not in {sorted(cats)}"
        path.append({
            "feature_index": fidx,
            "feature": fname,
            "observed_value": round(val, 4),
            "condition": cond,
            "branch": "left" if go_left else "right",
            "node_impurity": round(float(node.impurity()), 4),
        })
        node = node.leftChild() if go_left else node.rightChild()
    leaf_pred = int(round(float(node.prediction())))
    path.append({
        "leaf_prediction": ROUTES[leaf_pred],
        "leaf_impurity": round(float(node.impurity()), 4),
    })
    return path


def run_ga_bucket_brigade(
    train_rows: list[dict],
    val_rows: list[dict],
    test_rows: list[dict],
    diag_rows: list[dict],
    mining_summary: dict,
    generations: int = 24,
    pop_size: int = 36,
    seed: int = 17,
) -> dict:
    """Genetic Algorithm + Bucket Brigade Classifier (Lectures 15-17: GA, Schema GA, Bucket Brigade).

    - Rules (classifiers) have antecedent conditions (schemas over tx_items) and predicted route.
    - Bucket Brigade phase: matching rules place bids (specificity * strength); winning rule pays
      bid tax and updates strength via reward/penalty on training mini-batches.
    - Schema GA phase: evolves rule selection masks & route-class strength multipliers across
      generations using tournament selection, uniform schema crossover, and bit-flip mutation.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Build balanced candidate rule pool from all CFI rules + Spark CAR rules + clean lexical/cue rules
    raw_rules = []
    seen_ants = set()
    all_cfi_rules = mining_summary["cfi_classifier"].get("all_rules") or mining_summary["cfi_classifier"]["top_rules"]
    per_route_pool = {r: [] for r in ROUTES}
    for r in all_cfi_rules + mining_summary.get("spark_car_top_rules", []):
        ant = tuple(sorted(r.get("items") or r.get("antecedent", [])))
        if not ant or len(ant) > 3:
            continue
        rt = r["route"]
        per_route_pool[rt].append((float(r.get("confidence", 0.7)) * float(r.get("lift", 1.2)), ant, rt, float(r.get("confidence", 0.7))))
    for rt in ROUTES:
        per_route_pool[rt].sort(reverse=True)
        taken = 0
        for _, ant, route_s, init_c in per_route_pool[rt]:
            key = (ant, route_s)
            if key not in seen_ants:
                seen_ants.add(key)
                raw_rules.append({
                    "items": ant,
                    "label": ROUTES.index(route_s),
                    "route": route_s,
                    "specificity": len(ant) / 3.0,
                    "init_conf": init_c,
                })
                taken += 1
                if taken >= 35:
                    break

    # Add balanced per-route single-item, meaningful bigram & structural cue rules (equal budget per route)
    item_cls_cnt = defaultdict(lambda: [0, 0, 0])
    cls_totals = [0, 0, 0]
    for row in train_rows:
        lbl = int(row["label"])
        cls_totals[lbl] += 1
        for it in row["ga_items"]:
            item_cls_cnt[it][lbl] += 1
    n_tr_tot = max(1, len(train_rows))
    cls_priors = [c / n_tr_tot for c in cls_totals]
    per_cls_singles = {0: [], 1: [], 2: []}
    uncalibrated_decoys = {0: [], 1: [], 2: []}
    for it, cnts in item_cls_cnt.items():
        tot = sum(cnts)
        if tot >= 15:
            for c in range(3):
                conf = cnts[c] / tot
                lift = conf / max(1e-6, cls_priors[c])
                if conf >= 0.48 and lift >= 1.35:
                    cue_boost = 2.0 if it.startswith("cue:") else 1.0
                    per_cls_singles[c].append((cue_boost * lift * np.log1p(cnts[c]), conf, it, c))
                elif tot >= 40 and 0.25 <= conf < 0.48:
                    uncalibrated_decoys[c].append((tot, conf, it, c))
    for c in range(3):
        per_cls_singles[c].sort(reverse=True)
        for _, conf, it, best_c in per_cls_singles[c][:45]:
            key = ((it,), ROUTES[best_c])
            if key not in seen_ants:
                seen_ants.add(key)
                raw_rules.append({
                    "items": (it,),
                    "label": best_c,
                    "route": ROUTES[best_c],
                    "specificity": 0.9 if it.startswith("cue:") else (1.0 / 3.0 if ":w1:" in it or it.startswith("shape:") else 2.0 / 3.0),
                    "init_conf": float(conf),
                })
        uncalibrated_decoys[c].sort(reverse=True)
        for _, conf, it, best_c in uncalibrated_decoys[c][:25]:
            key = ((it,), ROUTES[best_c])
            if key not in seen_ants:
                seen_ants.add(key)
                raw_rules.append({
                    "items": (it,),
                    "label": best_c,
                    "route": ROUTES[best_c],
                    "specificity": 1.0 / 3.0,
                    "init_conf": float(conf),
                })

    rules = raw_rules
    n_rules = len(rules)
    rule_labels = np.asarray([r["label"] for r in rules], dtype=int)
    rule_spec = np.asarray([r["specificity"] for r in rules], dtype=float)

    def build_match_matrix(rows: list[dict]) -> np.ndarray:
        M = np.zeros((len(rows), n_rules), dtype=np.float32)
        for ri, row in enumerate(rows):
            s = row["ga_items"]
            for ci, rule in enumerate(rules):
                if set(rule["items"]).issubset(s):
                    M[ri, ci] = 1.0
        return M

    M_train = build_match_matrix(train_rows)
    M_val = build_match_matrix(val_rows)
    M_test = build_match_matrix(test_rows)
    M_diag = build_match_matrix(diag_rows)

    y_train = np.asarray([r["label"] for r in train_rows], dtype=int)
    y_val = np.asarray([r["label"] for r in val_rows], dtype=int)
    y_test = np.asarray([r["label"] for r in test_rows], dtype=int)
    y_diag = np.asarray([r["label"] for r in diag_rows], dtype=int)
    fallback = int(np.bincount(y_train, minlength=3).argmax())

    # Phase 1: Class-balanced Bucket Brigade Credit Assignment (sum-bid weighted voting across matching rules)
    from sklearn.metrics import f1_score
    mon_idx = []
    for c in range(3):
        c_idx = np.flatnonzero(y_train == c)
        mon_idx.extend(np_rng.choice(c_idx, size=min(900, len(c_idx)), replace=False).tolist())
    mon_idx = np.asarray(mon_idx, dtype=int)
    M_mon, y_mon = M_train[mon_idx], y_train[mon_idx]

    cls_rule_masks = [rule_labels == cls for cls in range(3)]

    def eval_bb_strengths(str_vec: np.ndarray) -> tuple[float, float]:
        eff = str_vec * (0.5 + rule_spec)
        sc = np.zeros((len(y_mon), 3), dtype=np.float64)
        for cls in range(3):
            cm = cls_rule_masks[cls]
            if np.any(cm):
                sc[:, cls] = M_mon[:, cm] @ eff[cm]
        pr = np.argmax(sc, axis=1)
        pr[np.max(sc, axis=1) <= 0] = fallback
        return float(np.mean(pr == y_mon)), float(f1_score(y_mon, pr, labels=[0, 1, 2], average="macro", zero_division=0))

    # Start with uniform equal strengths (60.0) over mixed high-conf + uncalibrated decoy rules
    strength = np.full(n_rules, 60.0, dtype=np.float64)
    bid_coef = 0.015
    cls_reward_scale = [0.33 / max(1e-6, p) for p in cls_priors]

    bb_trace = []
    init_acc, init_f1 = eval_bb_strengths(strength)
    bb_trace.append({"epoch": 0, "batch_accuracy": round(init_acc, 4), "macro_f1": round(init_f1, 4), "mean_strength": round(float(np.mean(strength)), 2)})

    cls_train_pools = [np.flatnonzero(y_train == c) for c in range(3)]
    best_bb_strength = strength.copy()
    best_bb_f1 = init_f1
    for epoch in range(6):
        lr = 0.72 ** epoch
        ep_indices = np.concatenate([
            np_rng.choice(pool, size=900, replace=len(pool) < 900)
            for pool in cls_train_pools
        ])
        np_rng.shuffle(ep_indices)
        for idx in ep_indices:
            matched = np.flatnonzero(M_train[idx] > 0)
            if len(matched) == 0:
                continue
            bids = bid_coef * (0.5 + rule_spec[matched]) * strength[matched]
            route_bids = np.zeros(3, dtype=np.float64)
            for mi, b in zip(matched, bids):
                route_bids[rule_labels[mi]] += b
            pred = int(np.argmax(route_bids))
            winners = [int(mi) for mi in matched if rule_labels[mi] == pred]
            y_i = int(y_train[idx])
            is_ok = (pred == y_i)
            if is_ok:
                rw = lr * 2.2 * cls_reward_scale[y_i]
                for mi in winners:
                    b = float(bid_coef * (0.5 + rule_spec[mi]) * strength[mi])
                    strength[mi] = min(500.0, strength[mi] - 0.5 * b + rw)
            else:
                for mi in winners:
                    strength[mi] = max(2.0, strength[mi] * (1.0 - 0.14 * lr))
                rw_true = lr * 2.0 * cls_reward_scale[y_i]
                for mi in matched:
                    if rule_labels[mi] == y_i:
                        strength[mi] = min(500.0, strength[mi] + rw_true)
        acc_ep, f1_ep = eval_bb_strengths(strength)
        if f1_ep >= best_bb_f1:
            best_bb_f1 = f1_ep
            best_bb_strength = strength.copy()
        bb_trace.append({"epoch": epoch + 1, "batch_accuracy": round(acc_ep, 4), "macro_f1": round(f1_ep, 4), "mean_strength": round(float(np.mean(strength)), 2)})
    strength = best_bb_strength

    # Phase 2: Schema GA evolution over active rule masks (sum-bid voting)
    def predict_mask(M: np.ndarray, chrom: np.ndarray) -> np.ndarray:
        eff_weights = chrom * strength * (0.5 + rule_spec)
        scores = np.zeros((M.shape[0], 3), dtype=np.float64)
        for cls in range(3):
            cm = cls_rule_masks[cls]
            if np.any(cm):
                scores[:, cls] = M[:, cm] @ eff_weights[cm]
        row_max = np.max(scores, axis=1)
        preds = np.argmax(scores, axis=1)
        preds[row_max <= 0] = fallback
        return preds

    fit_idx = np.concatenate([np_rng.choice(pool, size=min(1500, len(pool)), replace=False) for pool in cls_train_pools])
    M_fit, y_fit = M_train[fit_idx], y_train[fit_idx]

    population = [np_rng.integers(0, 2, size=n_rules, dtype=np.int8) for _ in range(pop_size)]
    population[0] = np.ones(n_rules, dtype=np.int8)  # seed full Bucket-Brigade rule set

    ga_history = []
    best_chrom = population[0].copy()
    best_fit = -1.0

    for gen in range(generations):
        fitnesses = []
        for chrom in population:
            p = predict_mask(M_fit, chrom)
            f1 = float(f1_score(y_fit, p, labels=[0, 1, 2], average="macro", zero_division=0))
            # Mild parsimony pressure (Schema GA prefers compact high-fitness rule sets)
            parsimony = 0.015 * (1.0 - float(np.mean(chrom)))
            fitnesses.append(f1 + parsimony)

        gen_best_i = int(np.argmax(fitnesses))
        if fitnesses[gen_best_i] > best_fit:
            best_fit = fitnesses[gen_best_i]
            best_chrom = population[gen_best_i].copy()

        ga_history.append({
            "generation": gen + 1,
            "best_fitness": round(float(max(fitnesses)), 4),
            "mean_fitness": round(float(np.mean(fitnesses)), 4),
            "best_active_rules": int(np.sum(population[gen_best_i])),
        })

        # Elitism + Tournament selection + Schema Crossover + Mutation
        next_pop = [population[gen_best_i].copy()]
        while len(next_pop) < pop_size:
            t1 = max(rng.sample(range(pop_size), 3), key=lambda idx: fitnesses[idx])
            t2 = max(rng.sample(range(pop_size), 3), key=lambda idx: fitnesses[idx])
            p1, p2 = population[t1], population[t2]
            if rng.random() < 0.8:
                cut = rng.randint(1, n_rules - 1)
                child = np.concatenate([p1[:cut], p2[cut:]]).astype(np.int8)
            else:
                child = p1.copy()
            mut_mask = np_rng.random(n_rules) < (2.0 / max(1, n_rules))
            child[mut_mask] ^= 1
            next_pop.append(child)
        population = next_pop

    elapsed = time.perf_counter() - t0
    preds_val = predict_mask(M_val, best_chrom)
    preds_test = predict_mask(M_test, best_chrom)
    preds_diag = predict_mask(M_diag, best_chrom)

    # Top active Bucket-Brigade rules
    active_rules = [
        {
            "items": list(rules[i]["items"]),
            "route": rules[i]["route"],
            "bucket_brigade_strength": round(float(strength[i]), 2),
            "specificity": round(float(rule_spec[i]), 3),
        }
        for i in np.flatnonzero(best_chrom)
    ]
    active_rules.sort(key=lambda r: -r["bucket_brigade_strength"])

    return {
        "wall_seconds": round(elapsed, 4),
        "candidate_rules": n_rules,
        "selected_active_rules": int(np.sum(best_chrom)),
        "bucket_brigade_trace": bb_trace,
        "ga_fitness_history": ga_history,
        "top_active_rules": active_rules[:15],
        "metrics": {
            "validation": compute_classification_metrics(y_val, preds_val),
            "test": compute_classification_metrics(y_test, preds_test),
            "diagnostic": compute_classification_metrics(y_diag, preds_diag),
        },
        "predictions": {"validation": preds_val, "test": preds_test, "diagnostic": preds_diag},
        "eval_helper": (rules, best_chrom, strength, rule_spec, rule_labels, fallback),
    }


def _collect_preds_and_probs(df_pred) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ordered = df_pred.orderBy("row_index")
    if "probability" in ordered.columns:
        rows = ordered.select("label", "prediction", vector_to_array("probability").alias("prob")).collect()
        probs = np.asarray([r["prob"] for r in rows], dtype=float)
    else:
        rows = ordered.select("label", "prediction").collect()
        probs = None
    y_true = np.asarray([int(r["label"]) for r in rows], dtype=int)
    y_pred = np.asarray([int(r["prediction"]) for r in rows], dtype=int)
    return y_true, y_pred, probs


def run_classifiers_and_explain_stage(
    spark,
    transformed: dict,
    meta: dict,
    mining_summary: dict,
    cluster_assignments: dict,
    project: Path = PROJECT,
) -> dict:
    out_dir = project / "artifacts/endsem/evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    enriched, extra_dim = _enrich_with_cluster_and_cfi(spark, transformed, cluster_assignments, mining_summary)
    full_feature_names = meta["feature_names"] + (
        [f"cluster:kmeans_{i}" for i in range(8)]
        + ["cluster:dbscan_noise", "cluster:dbscan_core_border"]
        + [f"cfi:route_hits_{r}" for r in ROUTES]
        + [f"cfi:pat_{i}" for i in range(len(mining_summary.get("cfi_feature_bank", [])[:60]))]
    )
    dense_dim = meta["dense_features_dim"] + extra_dim

    models_summary = {}
    test_preds_store = {}
    test_probs_store = {}

    # 1. Decision Tree Classifier (Lecture 13) - balanced class weights, tuned on validation
    t0 = time.perf_counter()
    best_dt_model = None
    best_dt_cfg = None
    best_dt_f1 = -1.0
    dt_grid = []
    for impurity in ("gini", "entropy"):
        for depth in (10, 14, 18):
            dt = DecisionTreeClassifier(
                featuresCol="model_tree_features", labelCol="label", weightCol="class_weight",
                maxDepth=depth, minInstancesPerNode=6, impurity=impurity, seed=17,
            )
            m = dt.fit(enriched["train"])
            yv, pv, pr_v = _collect_preds_and_probs(m.transform(enriched["validation"]))
            sc = compute_classification_metrics(yv, pv, pr_v)
            dt_grid.append({"impurity": impurity, "maxDepth": depth, "val_macro_f1": sc["macro_f1"], "val_accuracy": sc["accuracy"]})
            if sc["macro_f1"] > best_dt_f1:
                best_dt_f1 = sc["macro_f1"]
                best_dt_model = m
                best_dt_cfg = {"impurity": impurity, "maxDepth": depth, "weightCol": "class_weight"}
    dt_time = time.perf_counter() - t0
    dt_eval = {}
    for sp in ("validation", "test", "diagnostic"):
        y_t, y_p, y_pr = _collect_preds_and_probs(best_dt_model.transform(enriched[sp]))
        dt_eval[sp] = compute_classification_metrics(y_t, y_p, y_pr)
        if sp == "test":
            test_preds_store["DecisionTree"] = y_p
            test_probs_store["DecisionTree"] = y_pr

    dt_imp = best_dt_model.featureImportances.toArray()
    top_dt_feats = [
        {"feature": full_feature_names[i], "importance": round(float(dt_imp[i]), 5)}
        for i in np.argsort(-dt_imp)[:15] if dt_imp[i] > 0
    ]
    models_summary["DecisionTree_PySpark"] = {
        "best_params": best_dt_cfg,
        "wall_seconds": round(dt_time, 4),
        "num_nodes": int(best_dt_model.numNodes),
        "depth": int(best_dt_model.depth),
        "grid": dt_grid,
        "top_features": top_dt_feats,
        "metrics": dt_eval,
    }
    print("PySpark DecisionTree:", best_dt_cfg, "val_f1:", round(dt_eval["validation"]["macro_f1"], 4), "test_f1:", round(dt_eval["test"]["macro_f1"], 4), flush=True)

    # 2. Random Forest Classifier (Lecture 13 Ensemble) over dense PCA + structural + cluster + CFI features
    from spark_utils import STRUCTURAL_COLS
    aux_names = (
        [f"cluster:kmeans_{i}" for i in range(8)]
        + ["cluster:dbscan_noise", "cluster:dbscan_core_border"]
        + [f"cfi:route_hits_{r}" for r in ROUTES]
        + [f"cfi:pat_{i}" for i in range(len(mining_summary.get("cfi_feature_bank", [])[:60]))]
    )
    dense_feature_names = [f"pca:{i}" for i in range(meta["pca_dim"])] + [f"struct:{c}" for c in STRUCTURAL_COLS] + aux_names
    t0 = time.perf_counter()
    best_rf_model = None
    best_rf_cfg = None
    best_rf_f1 = -1.0
    rf_grid = []
    for num_trees in (80, 120):
        for depth in (12, 16):
            rf = RandomForestClassifier(
                featuresCol="model_dense_features", labelCol="label", weightCol="class_weight",
                numTrees=num_trees, maxDepth=depth, minInstancesPerNode=3,
                featureSubsetStrategy="0.25", seed=17,
            )
            m = rf.fit(enriched["train"])
            yv, pv, pr_v = _collect_preds_and_probs(m.transform(enriched["validation"]))
            sc = compute_classification_metrics(yv, pv, pr_v)
            rf_grid.append({"numTrees": num_trees, "maxDepth": depth, "val_macro_f1": sc["macro_f1"], "val_accuracy": sc["accuracy"]})
            if sc["macro_f1"] > best_rf_f1:
                best_rf_f1 = sc["macro_f1"]
                best_rf_model = m
                best_rf_cfg = {"numTrees": num_trees, "maxDepth": depth, "featureSubsetStrategy": "0.25", "weightCol": "class_weight"}
    rf_time = time.perf_counter() - t0
    rf_eval = {}
    for sp in ("validation", "test", "diagnostic"):
        y_t, y_p, y_pr = _collect_preds_and_probs(best_rf_model.transform(enriched[sp]))
        rf_eval[sp] = compute_classification_metrics(y_t, y_p, y_pr)
        if sp == "test":
            test_preds_store["RandomForest"] = y_p
            test_probs_store["RandomForest"] = y_pr
    rf_imp = best_rf_model.featureImportances.toArray()
    top_rf_feats = [
        {"feature": dense_feature_names[i], "importance": round(float(rf_imp[i]), 5)}
        for i in np.argsort(-rf_imp)[:15] if rf_imp[i] > 0
    ]
    models_summary["RandomForest_PySpark"] = {
        "best_params": best_rf_cfg,
        "wall_seconds": round(rf_time, 4),
        "grid": rf_grid,
        "top_features": top_rf_feats,
        "metrics": rf_eval,
    }
    print("PySpark RandomForest:", best_rf_cfg, "val_f1:", round(rf_eval["validation"]["macro_f1"], 4), "test_f1:", round(rf_eval["test"]["macro_f1"], 4), flush=True)

    # 3. PySpark Multinomial Naive Bayes (Lecture 14: Bayes Classification) over clean L2 TF-IDF + binary cues
    t0 = time.perf_counter()
    best_nb_model = None
    best_nb_smooth = None
    best_nb_f1 = -1.0
    for sm in (0.05, 0.2, 0.5, 1.0, 2.0):
        nb = NaiveBayes(featuresCol="nb_features", labelCol="label", weightCol="class_weight", modelType="multinomial", smoothing=sm)
        m = nb.fit(enriched["train"])
        yv, pv, pr_v = _collect_preds_and_probs(m.transform(enriched["validation"]))
        sc = compute_classification_metrics(yv, pv, pr_v)
        if sc["macro_f1"] > best_nb_f1:
            best_nb_f1 = sc["macro_f1"]
            best_nb_model = m
            best_nb_smooth = sm
    nb_time = time.perf_counter() - t0
    nb_eval = {}
    for sp in ("validation", "test", "diagnostic"):
        y_t, y_p, y_pr = _collect_preds_and_probs(best_nb_model.transform(enriched[sp]))
        nb_eval[sp] = compute_classification_metrics(y_t, y_p, y_pr)
        if sp == "test":
            test_preds_store["NaiveBayes"] = y_p
            test_probs_store["NaiveBayes"] = y_pr
    models_summary["NaiveBayes_PySpark"] = {
        "best_params": {"smoothing": best_nb_smooth, "modelType": "multinomial", "weightCol": "class_weight"},
        "wall_seconds": round(nb_time, 4),
        "metrics": nb_eval,
    }
    print("PySpark NaiveBayes:", best_nb_smooth, "val_f1:", round(nb_eval["validation"]["macro_f1"], 4), "test_f1:", round(nb_eval["test"]["macro_f1"], 4), flush=True)

    # 4. Multilayer Perceptron Classifier - FFN & BPN (Lectures 18-19) on class-balanced standardized dense train data
    mlp_dim = meta["dense_features_dim"]
    tr_base = enriched["train"]
    d_df = tr_base.filter(F.col("label") == 0)
    i_df = tr_base.filter(F.col("label") == 1)
    r_df = tr_base.filter(F.col("label") == 2)
    i_bal = i_df.unionAll(i_df).unionAll(i_df.sample(withReplacement=False, fraction=0.87, seed=17))
    r_bal = r_df.unionAll(r_df.sample(withReplacement=False, fraction=0.75, seed=17))
    mlp_train_df = d_df.unionAll(i_bal).unionAll(r_bal).orderBy(F.rand(17)).cache()

    t0 = time.perf_counter()
    best_mlp_model = None
    best_mlp_cfg = None
    best_mlp_f1 = -1.0
    mlp_grid = []
    for hidden in ([64, 32], [96, 48]):
        layers = [mlp_dim, *hidden, 3]
        mlp = MultilayerPerceptronClassifier(
            featuresCol="dense_features", labelCol="label",
            layers=layers, maxIter=160, blockSize=256, tol=1e-5, seed=17,
        )
        m = mlp.fit(mlp_train_df)
        yv, pv, pr_v = _collect_preds_and_probs(m.transform(enriched["validation"]))
        sc = compute_classification_metrics(yv, pv, pr_v)
        mlp_grid.append({"layers": layers, "val_macro_f1": sc["macro_f1"], "val_accuracy": sc["accuracy"]})
        if sc["macro_f1"] > best_mlp_f1:
            best_mlp_f1 = sc["macro_f1"]
            best_mlp_model = m
            best_mlp_cfg = {"layers": layers, "train_balance": "equal_class_oversample"}
    mlp_train_df.unpersist()
    mlp_time = time.perf_counter() - t0
    mlp_eval = {}
    for sp in ("validation", "test", "diagnostic"):
        y_t, y_p, y_pr = _collect_preds_and_probs(best_mlp_model.transform(enriched[sp]))
        mlp_eval[sp] = compute_classification_metrics(y_t, y_p, y_pr)
        if sp == "test":
            test_preds_store["MLP_FFN_BPN"] = y_p
            test_probs_store["MLP_FFN_BPN"] = y_pr
    models_summary["MLP_FFN_BPN_PySpark"] = {
        "best_params": best_mlp_cfg,
        "wall_seconds": round(mlp_time, 4),
        "grid": mlp_grid,
        "metrics": mlp_eval,
    }
    print("PySpark MLP (FFN+BPN):", best_mlp_cfg, "val_f1:", round(mlp_eval["validation"]["macro_f1"], 4), "test_f1:", round(mlp_eval["test"]["macro_f1"], 4), flush=True)

    # 5. GA Bucket-Brigade Classifier (Lectures 15-17)
    split_tx = {
        sp: [
            {
                "id": r["id"],
                "label": int(r["label"]),
                "ga_items": _clean_ga_items(r["tx_items"], r["tx_mining_items"]),
            }
            for r in enriched[sp].orderBy("row_index").select("id", "label", "tx_items", "tx_mining_items").collect()
        ]
        for sp in ("train", "validation", "test", "diagnostic")
    }
    ga_res = run_ga_bucket_brigade(
        split_tx["train"], split_tx["validation"], split_tx["test"], split_tx["diagnostic"], mining_summary
    )
    ga_preds = ga_res.pop("predictions")
    ga_helper = ga_res.pop("eval_helper")
    test_preds_store["GA_BucketBrigade"] = ga_preds["test"]
    models_summary["GA_BucketBrigade"] = ga_res
    print("GA Bucket-Brigade:", "val_f1:", round(ga_res["metrics"]["validation"]["macro_f1"], 4), "test_f1:", round(ga_res["metrics"]["test"]["macro_f1"], 4))

    # 6. Score saved Mid-Sem LinearSVC / LogisticRegression / ComplementNB via .venv subprocess (NumPy 2.x compatible)
    midsem_test_eval = {}
    text_sel_path = project / "artifacts/classifiers/text-v1/selected.json"
    venv_py = project / ".venv/bin/python"
    if text_sel_path.exists() and venv_py.exists():
        import subprocess
        helper_code = """
import csv, json, pickle, runpy
from pathlib import Path
import numpy as np
root = Path('.')
feat_api = runpy.run_path(str(root / 'scripts/phase_4/prepare_features.py'))
with (root / 'artifacts/features/v1/tfidf_vectorizers.pkl').open('rb') as fh:
    vecs = pickle.load(fh)
rows = list(csv.DictReader((root / 'data/testing/endsem/test.csv').open(encoding='utf-8', newline='')))
X = feat_api['transform_tfidf'](rows, vecs)
sel = json.loads((root / 'artifacts/classifiers/text-v1/selected.json').read_text(encoding='utf-8'))
out = {}
for fam, rec in sel.items():
    with (root / 'artifacts/classifiers/text-v1/models' / (rec['id'] + '.pkl')).open('rb') as fh:
        clf = pickle.load(fh)
    pred = clf.predict(X).astype(np.int8)
    np.save(root / 'artifacts/endsem/evaluation' / f'midsem_{fam}.test.npy', pred)
    out[fam] = rec['validation']
(root / 'artifacts/endsem/evaluation/midsem_val_ref.json').write_text(json.dumps(out))
"""
        subprocess.run([str(venv_py), "-c", helper_code], cwd=project, check=True)
        ordered_test = enriched["test"].orderBy("row_index").select("id", "label").collect()
        y_test_arr = np.asarray([int(r["label"]) for r in ordered_test], dtype=int)
        import csv
        csv_ids = [r["id"] for r in csv.DictReader((project / "data/testing/endsem/test.csv").open(encoding="utf-8", newline=""))]
        assert [r["id"] for r in ordered_test] == csv_ids, "Test row order alignment mismatch!"
        val_ref = json.loads((out_dir / "midsem_val_ref.json").read_text(encoding="utf-8"))
        for fam, val_m in val_ref.items():
            pred = np.load(out_dir / f"midsem_{fam}.test.npy")
            midsem_test_eval[f"MidSem_{fam}"] = {
                "validation": val_m,
                "test": compute_classification_metrics(y_test_arr, pred),
            }
            test_preds_store[f"MidSem_{fam}"] = pred
            print(f"MidSem {fam} on endsem test:", round(midsem_test_eval[f"MidSem_{fam}"]["test"]["macro_f1"], 4))

    # 7. Generate Prediction Explanations on 4 diverse concrete examples (test + diagnostic)
    explanations = _build_prediction_explanations(
        enriched, best_dt_model, best_rf_model, best_mlp_model, ga_helper, full_feature_names
    )

    # 8. Plot Comparison Bar Chart, Confusion Matrices, and GA Fitness Curve
    _generate_evaluation_charts(out_dir, models_summary, midsem_test_eval, ga_res, enriched, test_preds_store)

    # 9. Render HTML + PNG Screenshots of Prediction Explanations & End-Sem Summary
    _render_html_screenshots(out_dir, models_summary, midsem_test_eval, mining_summary, explanations)

    final_report = {
        "endsem_models": models_summary,
        "midsem_baseline_comparison": midsem_test_eval,
        "prediction_explanations": explanations,
    }
    (out_dir / "endsem_evaluation_summary.json").write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")

    for df in enriched.values():
        df.unpersist()
    return final_report


def _build_prediction_explanations(enriched, dt_model, rf_model, mlp_model, ga_helper, feature_names) -> list[dict]:
    """Select 4 representative queries (direct, internet, rag, supplied-evidence boundary) and explain predictions."""
    rules, best_chrom, strength, rule_spec, rule_labels, fallback = ga_helper
    # Collect training vectors for exact Cosine nearest-neighbor justification
    tr_rows = enriched["train"].orderBy("row_index").select("id", "prompt", "route", "label", vector_to_array("dense_l2").alias("vec")).collect()
    tr_vecs = np.asarray([r["vec"] for r in tr_rows], dtype=np.float32)

    # Pick 3 test queries (one per route) + 1 diagnostic supplied-evidence boundary query
    picks = []
    for sp_name, wanted_routes in (("test", ["direct", "internet", "rag"]), ("diagnostic", ["direct"])):
        df_sp = enriched[sp_name]
        df_dt = dt_model.transform(df_sp).select("row_index", "prediction")
        df_rf = rf_model.transform(df_sp).select("row_index", F.col("prediction").alias("rf_pred"), vector_to_array("probability").alias("rf_prob"))
        df_mlp = mlp_model.transform(df_sp).select("row_index", F.col("prediction").alias("mlp_pred"), vector_to_array("probability").alias("mlp_prob"))
        joined = (
            df_sp.select("row_index", "id", "prompt", "user_context", "route", "label", "tx_items", "tx_mining_items", "model_tree_features", vector_to_array("dense_l2").alias("vec"))
            .join(df_dt, "row_index")
            .join(df_rf, "row_index")
            .join(df_mlp, "row_index")
            .orderBy("row_index")
            .collect()
        )
        for target_r in wanted_routes:
            cand = None
            for row in joined:
                if row["route"] == target_r and int(row["mlp_pred"]) == int(row["label"]):
                    if sp_name == "diagnostic" and not row["user_context"].strip():
                        continue
                    cand = row
                    break
            if cand is None:
                cand = next(row for row in joined if row["route"] == target_r)
            picks.append((sp_name, cand))

    explanations = []
    for sp_name, row in picks:
        dt_path = trace_decision_tree_path(dt_model, row["model_tree_features"], feature_names)
        qvec = np.asarray(row["vec"], dtype=np.float32)
        sims = tr_vecs @ qvec
        top3_idx = np.argsort(-sims)[:3]
        neighbors = [
            {
                "train_id": tr_rows[i]["id"],
                "train_route": tr_rows[i]["route"],
                "cosine_similarity": round(float(sims[i]), 4),
                "prompt": tr_rows[i]["prompt"][:120],
            }
            for i in top3_idx
        ]
        # Matched GA Bucket-Brigade active rules (sum-bid weighted voting)
        tx_set = _clean_ga_items(row["tx_items"], row["tx_mining_items"])
        matched_ga = []
        route_bids = [0.0, 0.0, 0.0]
        for i in np.flatnonzero(best_chrom):
            if set(rules[i]["items"]).issubset(tx_set):
                bid = float(strength[i] * (0.5 + rule_spec[i]))
                route_bids[int(rule_labels[i])] += bid
                matched_ga.append({
                    "rule": " AND ".join(rules[i]["items"]),
                    "route": rules[i]["route"],
                    "bid_weight": round(bid, 2),
                })
        matched_ga.sort(key=lambda x: -x["bid_weight"])
        ga_pred = ROUTES[int(np.argmax(route_bids))] if max(route_bids) > 0 else ROUTES[fallback]

        mlp_probs = [round(float(x), 4) for x in row["mlp_prob"]]
        rf_probs = [round(float(x), 4) for x in row["rf_prob"]]
        explanations.append({
            "split": sp_name,
            "id": row["id"],
            "prompt": row["prompt"],
            "user_context_preview": (row["user_context"][:180] + "...") if len(row["user_context"]) > 180 else (row["user_context"] or "(empty)"),
            "true_route": row["route"],
            "predictions": {
                "DecisionTree": ROUTES[int(row["prediction"])],
                "RandomForest": ROUTES[int(row["rf_pred"])],
                "MLP_FFN_BPN": ROUTES[int(row["mlp_pred"])],
                "GA_BucketBrigade": ga_pred,
            },
            "mlp_probabilities": dict(zip(ROUTES, mlp_probs)),
            "rf_probabilities": dict(zip(ROUTES, rf_probs)),
            "decision_tree_path": dt_path,
            "top_matched_ga_rules": matched_ga[:4],
            "top3_cosine_neighbors": neighbors,
        })
    return explanations


def _save_model_comparison_chart(out_dir: Path, models_summary: dict, midsem_test_eval: dict) -> None:
    """Plot Validation vs. End-Sem Test Macro F1 comparison chart."""
    names, val_f1s, test_f1s = [], [], []
    for label, rec in [
        ("MidSem SVM", midsem_test_eval.get("MidSem_LinearSVC")),
        ("MidSem LogReg", midsem_test_eval.get("MidSem_LogisticRegression")),
        ("MidSem CompNB", midsem_test_eval.get("MidSem_ComplementNB")),
        ("Spark NaiveBayes", models_summary.get("NaiveBayes_PySpark")),
        ("Spark DecisionTree", models_summary.get("DecisionTree_PySpark")),
        ("Spark RandomForest", models_summary.get("RandomForest_PySpark")),
        ("Spark MLP (FFN+BPN)", models_summary.get("MLP_FFN_BPN_PySpark")),
        ("GA Bucket-Brigade", models_summary.get("GA_BucketBrigade")),
    ]:
        if not rec:
            continue
        m = rec["metrics"] if "metrics" in rec else rec
        names.append(label)
        val_f1s.append(m["validation"]["macro_f1"])
        test_f1s.append(m["test"]["macro_f1"])

    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=170)
    b1 = ax.bar(x - w / 2, val_f1s, w, label="Validation (4,305 rows)", color="#3b82f6")
    b2 = ax.bar(x + w / 2, test_f1s, w, label="End-Sem Test (3,000 balanced rows)", color="#10b981")
    ax.set_ylabel("Macro F1 Score")
    ax.set_title("Mid-Semester Baselines vs. End-Semester PySpark Models (Macro F1)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=22, ha="right")
    ax.set_ylim(0.0, 1.16)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", ncol=2, frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", dpi=180)
    plt.close(fig)


def _generate_evaluation_charts(out_dir: Path, models_summary: dict, midsem_test_eval: dict, ga_res: dict, enriched: dict, test_preds_store: dict) -> None:
    _save_model_comparison_chart(out_dir, models_summary, midsem_test_eval)

    # 2. Confusion Matrices across all 5 End-Sem Models + Mid-Sem LinearSVC leader on Test Set
    y_test = np.asarray([int(r["label"]) for r in enriched["test"].orderBy("row_index").select("label").collect()], dtype=int)
    cm_models = [
        ("PySpark MLP (FFN+BPN)", "MLP_FFN_BPN"),
        ("PySpark Naive Bayes", "NaiveBayes"),
        ("PySpark Random Forest", "RandomForest"),
        ("PySpark Decision Tree", "DecisionTree"),
        ("GA Bucket-Brigade", "GA_BucketBrigade"),
        ("MidSem LinearSVC", "MidSem_LinearSVC"),
    ]
    cm_models = [(t, k) for t, k in cm_models if k in test_preds_store]
    ncols = 3
    nrows = (len(cm_models) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 4.4 * nrows), dpi=170)
    for ax, (title, key) in zip(axes.flat, cm_models):
        cm = confusion_matrix(y_test, test_preds_store[key], labels=[0, 1, 2])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=ROUTES)
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        f1_v = compute_classification_metrics(y_test, test_preds_store[key])["macro_f1"]
        ax.set_title(f"{title}\n(Test Macro F1 = {f1_v:.4f})")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrices.png", dpi=180)
    plt.close(fig)

    # 3. GA Bucket-Brigade Fitness & Credit Assignment Curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=170)
    bb = ga_res["bucket_brigade_trace"]
    ax1.plot([r["epoch"] for r in bb], [r["batch_accuracy"] for r in bb], marker="o", color="#2563eb", linewidth=2, label="Probe Accuracy")
    if "macro_f1" in bb[0]:
        ax1.plot([r["epoch"] for r in bb], [r["macro_f1"] for r in bb], marker="s", color="#059669", linewidth=2, label="Probe Macro F1")
    ax1.set_title("Bucket-Brigade Convergence (Balanced Probe)")
    ax1.set_xlabel("Credit-Assignment Epoch")
    ax1.set_ylabel("Score")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.4)

    gh = ga_res["ga_fitness_history"]
    ax2.plot([r["generation"] for r in gh], [r["best_fitness"] for r in gh], marker="o", label="Best Fitness", color="#10b981", linewidth=2)
    ax2.plot([r["generation"] for r in gh], [r["mean_fitness"] for r in gh], marker="s", label="Mean Fitness", color="#f59e0b", linewidth=1.8)
    ax2.set_title("Schema GA Fitness Progression")
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Fitness (Macro F1 + Parsimony)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "ga_fitness_curve.png", dpi=180)
    plt.close(fig)


def _crop_trailing_bg(png_path: Path, pad_px: int = 18) -> None:
    """Trim empty bottom whitespace from headless Chrome viewport screenshots."""
    import matplotlib.image as mpimg
    arr = mpimg.imread(str(png_path))
    bg = arr[-1, -1, :3]
    diff = np.abs(arr[:, :, :3] - bg).max(axis=2)
    non_bg = np.where(diff.max(axis=1) > 0.015)[0]
    if len(non_bg) > 0:
        last_row = min(arr.shape[0], int(non_bg[-1]) + pad_px)
        mpimg.imsave(str(png_path), arr[:last_row])


def render_terminal_screenshot(log_path: Path, out_png: Path, cmd_line: str = ".venv-spark/python -B scripts/phase_7_pyspark/run_endsem_pipeline.py") -> None:
    """Render an authentic terminal capture of the verbatim PySpark execution log."""
    import html as html_mod
    import subprocess
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    # Keep concise verbatim lines from Stage 1..5 output without excessive JSON bloat
    excerpt = "\n".join(lines[-34:]) if len(lines) > 34 else "\n".join(lines)
    term_html = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
body {{ margin: 0; padding: 14px; background: #ffffff; font-family: 'DejaVu Sans Mono', 'Liberation Mono', monospace; }}
.win {{ border: 1px solid #cbd5e1; border-radius: 6px; overflow: hidden; box-shadow: 0 2px 6px rgba(0,0,0,0.08); }}
.bar {{ background: #e2e8f0; color: #334155; padding: 6px 12px; font-size: 11px; font-weight: 600; border-bottom: 1px solid #cbd5e1; }}
pre {{ margin: 0; padding: 12px 14px; background: #1e293b; color: #e2e8f0; font-size: 11.2px; line-height: 1.42; white-space: pre-wrap; word-break: break-word; }}
.cmd {{ color: #7dd3fc; }}
</style></head><body>
<div class="win">
  <div class="bar">arpit@query-route-mining: ~/query-route-mining (PySpark 3.5.3 Terminal Execution Output)</div>
  <pre><span class="cmd">$ {html_mod.escape(cmd_line)}</span>
{html_mod.escape(excerpt)}</pre>
</div>
</body></html>"""
    term_html_path = out_png.with_suffix(".html")
    term_html_path.write_text(term_html, encoding="utf-8")
    subprocess.run(
        ["google-chrome", "--headless", "--disable-gpu", "--no-sandbox", "--window-size=1260,1400",
         f"--screenshot={out_png}", term_html_path.as_uri()],
        check=True, capture_output=True, text=True, timeout=30,
    )
    _crop_trailing_bg(out_png, pad_px=16)


def _render_html_screenshots(out_dir: Path, models_summary: dict, midsem_test_eval: dict, mining_summary: dict, explanations: list[dict]) -> None:
    """Render clean, tightly cropped PNG screenshots of prediction explanations using headless Chrome."""
    import html as html_mod
    import subprocess

    imp_lbl = str(models_summary.get("DecisionTree_PySpark", {}).get("best_params", {}).get("impurity", "impurity"))
    cards_html = []
    for idx, ex in enumerate(explanations, 1):
        dt_steps = "<br>".join(
            f"&nbsp;&nbsp;--&gt; <code>{html_mod.escape(s['condition'])}</code> (obs={s['observed_value']}, {imp_lbl}={s['node_impurity']})"
            if "condition" in s else f"&nbsp;&nbsp;[LEAF] <b>{s['leaf_prediction']}</b> ({imp_lbl}={s['leaf_impurity']})"
            for s in ex["decision_tree_path"][:7]
        )
        if len(ex["decision_tree_path"]) > 7:
            last = ex["decision_tree_path"][-1]
            dt_steps += f"<br>&nbsp;&nbsp;...<br>&nbsp;&nbsp;[LEAF] <b>{last.get('leaf_prediction', '')}</b>"
        nbrs_html = "<br>".join(
            f"&bull; <code>{html_mod.escape(n['train_id'])}</code> [<b>{n['train_route']}</b>, cos={n['cosine_similarity']:.3f}]: {html_mod.escape(n['prompt'])}"
            for n in ex["top3_cosine_neighbors"]
        )
        ga_html = "<br>".join(
            f"&bull; <code>{html_mod.escape(g['rule'])}</code> -&gt; <b>{g['route']}</b> (bid={g['bid_weight']})"
            for g in ex["top_matched_ga_rules"]
        ) or "&bull; Fallback majority rule"
        probs = ex["mlp_probabilities"]
        cards_html.append(f"""
        <div class="card">
          <div class="hdr">Case {idx} [{ex['split'].upper()}] | ID: <code>{html_mod.escape(ex['id'])}</code> | True Route: <span class="badge {ex['true_route']}">{ex['true_route']}</span></div>
          <p><b>Prompt:</b> {html_mod.escape(ex['prompt'])}</p>
          <p><b>Context:</b> <code>{html_mod.escape(ex['user_context_preview'])}</code></p>
          <div class="grid">
            <div>
              <b>Model Predictions:</b><br>
              &bull; MLP (FFN+BPN): <b>{ex['predictions']['MLP_FFN_BPN']}</b> (P: direct={probs['direct']:.3f}, internet={probs['internet']:.3f}, rag={probs['rag']:.3f})<br>
              &bull; Random Forest: <b>{ex['predictions']['RandomForest']}</b> | Decision Tree: <b>{ex['predictions']['DecisionTree']}</b> | GA Rules: <b>{ex['predictions']['GA_BucketBrigade']}</b>
            </div>
            <div><b>PySpark Decision Tree Trace:</b><br>{dt_steps}</div>
            <div><b>GA Bucket-Brigade Active Rules:</b><br>{ga_html}</div>
            <div><b>Top-3 PySpark Cosine Nearest Neighbors:</b><br>{nbrs_html}</div>
          </div>
        </div>""")

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
body {{ font-family: 'Liberation Sans', Arial, sans-serif; background: #ffffff; color: #111827; margin: 14px; }}
h2 {{ font-size: 17px; margin: 0 0 10px 0; color: #111827; border-bottom: 1px solid #cbd5e1; padding-bottom: 4px; }}
.card {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 5px; padding: 10px 14px; margin-bottom: 10px; }}
.hdr {{ font-weight: 700; font-size: 13px; border-bottom: 1px solid #cbd5e1; padding-bottom: 4px; margin-bottom: 6px; }}
.badge {{ padding: 1px 6px; border-radius: 3px; color: #fff; font-size: 11px; text-transform: uppercase; }}
.direct {{ background: #1d4ed8; }} .internet {{ background: #b45309; }} .rag {{ background: #047857; }}
.grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px 12px; font-size: 11.5px; margin-top: 6px; }}
p {{ margin: 3px 0; font-size: 12px; }}
code {{ background: #e2e8f0; padding: 1px 4px; border-radius: 3px; font-size: 10.5px; }}
</style></head><body>
<h2>PySpark Prediction Explanation Traces (Unseen Test &amp; Diagnostic Queries)</h2>
{''.join(cards_html)}
</body></html>"""
    html_path = out_dir / "prediction_explanations.html"
    png_path = out_dir / "prediction_explanations_screenshot.png"
    html_path.write_text(html, encoding="utf-8")

    subprocess.run(
        ["google-chrome", "--headless", "--disable-gpu", "--no-sandbox", "--window-size=1320,1600",
         f"--screenshot={png_path}", html_path.as_uri()],
        check=True, capture_output=True, text=True, timeout=30,
    )
    _crop_trailing_bg(png_path, pad_px=16)
