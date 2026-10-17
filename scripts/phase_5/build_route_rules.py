"""Training-only class association rules; grouped validation selects a bounded baseline.

This is a CBA-inspired ordered-covering variant, not a reproduction of CBA:
bounded antecedents from verified FIM, confidence subset pruning, group floor,
fixed global training-majority fallback, no pessimistic-error or prefix pruning.
Test data is never opened. Metadata is used only for groups and diagnostics.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from functools import lru_cache
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import platform
import sqlite3
import time

import numpy as np
from scipy import sparse
from sklearn.metrics import classification_report, confusion_matrix, f1_score

PROJECT = Path(__file__).resolve().parents[2]
ROUTES = ("direct", "internet", "rag")


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def positions(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def vertical(transactions, vocabulary_size):
    masks = [0] * (vocabulary_size + 1)
    for index, transaction in enumerate(transactions):
        bit = 1 << index
        for item in transaction:
            if not 1 <= item <= vocabulary_size:
                raise ValueError("Unknown item")
            masks[item] |= bit
    return masks


def matches(items, masks):
    result = masks[items[0]]
    for item in items[1:]:
        result &= masks[item]
    return result


def class_masks(labels):
    masks = [0] * len(ROUTES)
    for index, label in enumerate(labels):
        masks[int(label)] |= 1 << index
    return masks


def implied_items(vocabulary):
    result = {identifier: set() for identifier in vocabulary.values()}
    for text, identifier in vocabulary.items():
        if text.startswith("shape:"):
            continue
        field, kind, value = text.split(":", 2)
        if kind == "w2":
            result[identifier].update(vocabulary[field + ":w1:" + word] for word in value.split()
                                      if field + ":w1:" + word in vocabulary)
        if field == "user_context":
            result[identifier].add(vocabulary["shape:context:present"])
    empty, zero = vocabulary.get("shape:context:empty"), vocabulary.get("shape:context_words:0")
    if empty and zero:
        result[empty].add(zero)
        result[zero].add(empty)
    for name, identifier in vocabulary.items():
        if name.startswith("shape:context_words:") and name != "shape:context_words:0":
            result[identifier].add(vocabulary["shape:context:present"])
    return result


def logically_redundant(items, implications):
    selected = set(items)
    return any(implications[item] & (selected - {item}) for item in items)


def dominated(items, joint, count, label, masks, label_masks, subset_stats):
    """Exact rational comparison. Subsets have >= joint/group support automatically."""
    for size in range(1, len(items)):
        for subset in combinations(items, size):
            n, counts = subset_stats(subset)
            if counts[label] * count >= joint * n:
                return True
    return False


def load_split(project, split, size):
    features = project / "artifacts/features/v1"
    folder = project / "data/development/v1"
    with (folder / (split + ".csv")).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    metadata = [json.loads(line) for line in (folder / (split + ".metadata.jsonl")).read_text(encoding="utf-8").splitlines()]
    with (features / (split + ".rows.csv")).open(encoding="utf-8", newline="") as handle:
        alignment = list(csv.DictReader(handle))
    transactions = [tuple(map(int, line.split())) for line in (features / (split + ".transactions.txt")).read_text().splitlines()]
    labels = np.load(features / (split + ".targets.npy"), allow_pickle=False)
    if not len(rows) == len(metadata) == len(alignment) == len(transactions) == len(labels):
        raise ValueError("Row count mismatch")
    for index, (row, meta, aligned, target) in enumerate(zip(rows, metadata, alignment, labels)):
        if row["id"] != meta["id"] or row["id"] != aligned["id"] or int(aligned["row_index"]) != index or row["route"] != ROUTES[int(target)]:
            raise ValueError("Row/target alignment mismatch")
    return {"rows": rows, "metadata": metadata, "labels": labels, "transactions": transactions,
            "masks": vertical(transactions, size), "class_masks": class_masks(labels)}


def verify_upstream(project):
    inputs = {}
    for relative in ("artifacts/features/v1/audit.json", "artifacts/mining/v4/audit.json"):
        path = project / relative
        audit = json.loads(path.read_text(encoding="utf-8"))
        inputs[relative] = sha(path)
        for name, expected in audit["input_sha256"].items():
            if sha(project / name) != expected:
                raise ValueError("Changed frozen input: " + name)
            inputs[name] = expected
        # Verify the outputs this step consumes. The mining comparison's complete
        # raw outputs were already independently verified in its frozen campaign.
        needed = {"transaction_vocabulary.json", "config.json", "train.transactions.txt", "validation.transactions.txt",
                  "train.rows.csv", "validation.rows.csv", "train.targets.npy", "validation.targets.npy", "patterns-s25.sqlite"}
        for name, expected in audit["output_sha256"].items():
            if name in needed:
                output = path.parent / name
                if sha(output) != expected:
                    raise ValueError("Changed frozen artifact: " + str(output))
                inputs[str(output.relative_to(project)).replace("\\", "/")] = expected
    return inputs


def generate_candidates(database, train, vocabulary, output, config):
    masks, label_masks = train["masks"], train["class_masks"]
    totals = [mask.bit_count() for mask in label_masks]
    n = len(train["labels"])
    groups = [row["development_group_id"] for row in train["metadata"]]
    implications = implied_items(vocabulary)
    counters = Counter()
    started = time.monotonic()

    @lru_cache(maxsize=250000)
    def subset_stats(items):
        mask = matches(items, masks)
        return mask.bit_count(), tuple((mask & target).bit_count() for target in label_masks)

    with closing(sqlite3.connect(database)) as source, closing(sqlite3.connect(output)) as dest:
        dest.execute("CREATE TABLE rules(a INTEGER,b INTEGER,c INTEGER,label INTEGER,n INTEGER,joint INTEGER,correct_groups INTEGER,confidence REAL,lift REAL,PRIMARY KEY(a,b,c,label)) WITHOUT ROWID")
        pending = []
        for a, b, c, count in source.execute("SELECT a,b,c,support FROM patterns ORDER BY a,b,c"):
            counters["patterns_scanned"] += 1
            if counters["patterns_scanned"] % 250000 == 0:
                print(json.dumps({"scanned": counters["patterns_scanned"], "candidates": counters["candidate_rules"], "seconds": round(time.monotonic()-started, 1)}), flush=True)
            items = tuple(x for x in (a, b, c) if x)
            if logically_redundant(items, implications):
                counters["logical_pruned"] += 1
                continue
            mask = matches(items, masks)
            if mask.bit_count() != count:
                raise ValueError("Training recount disagrees with verified FIM")
            counts = [(mask & target).bit_count() for target in label_masks]
            label = max(range(len(ROUTES)), key=lambda value: (counts[value], -value))
            joint = counts[label]
            confidence, lift = joint / count, joint * n / (count * totals[label])
            if joint < min(config["min_joint_counts"]) or confidence < min(config["min_confidences"]) or lift < min(config["min_lifts"]):
                counters["below_base_thresholds"] += 1
                continue
            if dominated(items, joint, count, label, masks, label_masks, subset_stats):
                counters["subset_confidence_pruned"] += 1
                continue
            correct = mask & label_masks[label]
            distinct = len({groups[index] for index in positions(correct)})
            if distinct < min(config["min_correct_groups"]):
                counters["insufficient_correct_groups"] += 1
                continue
            pending.append((a, b, c, label, count, joint, distinct, confidence, lift))
            counters["candidate_rules"] += 1
            if len(pending) >= 5000:
                dest.executemany("INSERT INTO rules VALUES(?,?,?,?,?,?,?,?,?)", pending)
                dest.commit()
                pending.clear()
        dest.executemany("INSERT INTO rules VALUES(?,?,?,?,?,?,?,?,?)", pending)
        dest.commit()
    counters["seconds"] = time.monotonic() - started
    return dict(counters)


def ordered_cover(candidates, masks, label_masks, size):
    """Training-only rule selection; no validation features or labels are accepted."""
    remaining = (1 << size) - 1
    selected, seen = [], set()
    equivalent = inactive = 0
    for rule in sorted(candidates, key=lambda r: (-r["confidence"], -r["joint"], len(r["items"]), r["items"], r["label"])):
        cover = matches(rule["items"], masks)
        identity = (cover, rule["label"])
        if identity in seen:
            equivalent += 1
            continue
        seen.add(identity)
        fresh = cover & remaining
        if not fresh & label_masks[rule["label"]]:
            inactive += 1
            continue
        selected.append(rule)
        remaining &= ~cover
    return selected, {"equivalent_coverage_pruned": equivalent, "no_new_correct_row_pruned": inactive}


def predict(rules, masks, size, fallback):
    prediction = np.full(size, fallback, dtype=np.int8)
    first = np.full(size, -1, dtype=np.int32)
    remaining = (1 << size) - 1
    any_route = [0] * len(ROUTES)
    for index, rule in enumerate(rules):
        cover = matches(rule["items"], masks)
        any_route[rule["label"]] |= cover
        fresh = cover & remaining
        for row in positions(fresh):
            prediction[row], first[row] = rule["label"], index
        remaining &= ~cover
    conflict = 0
    for left, right in combinations(any_route, 2):
        conflict |= left & right
    return prediction, first, conflict.bit_count()


def metrics(labels, prediction, first=None):
    result = {"rows": len(labels), "macro_f1": float(f1_score(labels, prediction, labels=[0, 1, 2], average="macro", zero_division=0)),
              "accuracy": float(np.mean(labels == prediction)),
              "per_route": classification_report(labels, prediction, labels=[0, 1, 2], target_names=ROUTES, output_dict=True, zero_division=0),
              "confusion_matrix": confusion_matrix(labels, prediction, labels=[0, 1, 2]).tolist()}
    if first is not None:
        matched = first >= 0
        result.update({"rule_coverage": float(np.mean(matched)), "fallback_rows": int(np.sum(~matched)),
                       "matched_accuracy": float(np.mean(labels[matched] == prediction[matched])) if np.any(matched) else None})
    return result


def select_settings(database, train, validation, config):
    with closing(sqlite3.connect(database)) as connection:
        bank = [{"items": tuple(x for x in (a, b, c) if x), "label": label, "antecedent_count": count,
                 "joint": joint, "correct_groups": groups, "confidence": confidence, "lift": lift}
                for a, b, c, label, count, joint, groups, confidence, lift in connection.execute("SELECT * FROM rules")]
    fallback = int(np.argmax(np.bincount(train["labels"], minlength=3)))
    results, models = [], {}
    for support, confidence, lift, group_floor in product(config["min_joint_counts"], config["min_confidences"], config["min_lifts"], config["min_correct_groups"]):
        settings = {"min_joint_count": support, "min_confidence": confidence, "min_lift": lift, "min_correct_groups": group_floor}
        filtered = [r for r in bank if r["joint"] >= support and r["confidence"] >= confidence and r["lift"] >= lift and r["correct_groups"] >= group_floor]
        rules, pruning = ordered_cover(filtered, train["masks"], train["class_masks"], len(train["labels"]))
        prediction, first, conflicts = predict(rules, validation["masks"], len(validation["labels"]), fallback)
        identifier = f"s{support}-c{confidence}-l{lift}-g{group_floor}"
        result = {"id": identifier, "settings": settings, "eligible_rules": len(filtered), "rules": len(rules),
                  "validation": metrics(validation["labels"], prediction, first), "conflicting_validation_rows": conflicts, **pruning}
        results.append(result)
        models[identifier] = rules
        print(json.dumps({"setting": identifier, "rules": len(rules), "validation_macro_f1": result["validation"]["macro_f1"]}), flush=True)
    best = min(results, key=lambda r: (-r["validation"]["macro_f1"], r["rules"], -r["settings"]["min_joint_count"],
                                     -r["settings"]["min_confidence"], -r["settings"]["min_lift"], -r["settings"]["min_correct_groups"]))
    return results, best, models[best["id"]], fallback


def indicators(rules, masks, size):
    rows, columns = [], []
    for column, rule in enumerate(rules):
        found = list(positions(matches(rule["items"], masks)))
        rows.extend(found)
        columns.extend([column] * len(found))
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, columns)), shape=(size, len(rules)))


def diagnostics(rules, split, fallback, inverse):
    labels, masks = split["labels"], split["masks"]
    prediction, first, conflicts = predict(rules, masks, len(labels), fallback)
    subgroups = defaultdict(list)
    for index, (row, meta) in enumerate(zip(split["rows"], split["metadata"])):
        subgroups["source/" + meta["source_dataset"]].append(index)
        subgroups["context/" + ("present" if row["user_context"].strip() else "empty")].append(index)
        if meta.get("training_v1", {}).get("selection_reason") != "retain_all_eligible_source_records":
            subgroups["selection/" + meta.get("training_v1", {}).get("selection_reason", "unknown")].append(index)
    grouped = {name: metrics(labels[indices], prediction[indices], first[indices]) for name, indices in sorted(subgroups.items())}
    ablations = {}
    for name, prefix in (("remove_prompt_rules", "prompt:"), ("remove_context_rules", "user_context:"), ("remove_shape_rules", "shape:")):
        reduced = [rule for rule in rules if not any(inverse[item].startswith(prefix) for item in rule["items"])]
        p, f, _ = predict(reduced, masks, len(labels), fallback)
        ablations[name] = {"rules": len(reduced), **metrics(labels, p, f)}
    return {"overall": metrics(labels, prediction, first), "conflicting_rows": conflicts,
            "subgroups": grouped, "fixed_model_rule_removal_diagnostics": ablations}, prediction, first


def build(project=PROJECT):
    project = Path(project).resolve()
    output = project / "artifacts/arm/v1"
    if output.exists():
        raise FileExistsError("Immutable output exists; verify it or use a new version")
    config_path = project / "scripts/phase_5/arm_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    inputs = verify_upstream(project)
    inputs[str(config_path.relative_to(project)).replace("\\", "/")] = sha(config_path)
    inputs["scripts/phase_5/build_route_rules.py"] = sha(project / "scripts/phase_5/build_route_rules.py")
    vocabulary = json.loads((project / "artifacts/features/v1/transaction_vocabulary.json").read_text(encoding="utf-8"))
    inverse = {value: name for name, value in vocabulary.items()}
    train = load_split(project, "train", len(vocabulary))
    validation = load_split(project, "validation", len(vocabulary))
    if {m["development_group_id"] for m in train["metadata"]} & {m["development_group_id"] for m in validation["metadata"]}:
        raise ValueError("Cross-split dependency group")
    output.mkdir(parents=True)
    save_json(output / "config.json", config)
    candidate_counts = generate_candidates(project / "artifacts/mining/v4/patterns-s25.sqlite", train, vocabulary, output / "candidates.sqlite", config)
    save_json(output / "candidate-audit.json", candidate_counts)
    results, best, rules, fallback = select_settings(output / "candidates.sqlite", train, validation, config)
    save_json(output / "validation-grid.json", results)
    model = {"routes": ROUTES, "fallback_route": ROUTES[fallback], "selected_setting": best, "rules": rules,
             "input_fields": ["prompt", "user_context"], "transaction_vocabulary_sha256": sha(project / "artifacts/features/v1/transaction_vocabulary.json")}
    save_json(output / "model.json", model)
    split_diagnostics = {}
    for name, split in (("train", train), ("validation", validation)):
        review, prediction, first = diagnostics(rules, split, fallback, inverse)
        split_diagnostics[name] = review
        sparse.save_npz(output / (name + ".arm.npz"), indicators(rules, split["masks"], len(split["labels"])))
        with (output / (name + ".predictions.csv")).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["row_index", "id", "true_route", "predicted_route", "first_rule_index"])
            for i, (row, p, f) in enumerate(zip(split["rows"], prediction, first)):
                writer.writerow([i, row["id"], row["route"], ROUTES[int(p)], int(f)])
    save_json(output / "diagnostics.json", split_diagnostics)
    majority = {name: metrics(split["labels"], np.full(len(split["labels"]), fallback)) for name, split in (("train", train), ("validation", validation))}
    save_json(output / "majority-baseline.json", majority)
    decoded = []
    for index, rule in enumerate(rules):
        record = {**rule, "index": index, "antecedent": [inverse[item] for item in rule["items"]], "route": ROUTES[rule["label"]],
                  "joint_support_fraction": rule["joint"] / len(train["labels"])}
        train_mask = matches(rule["items"], train["masks"])
        sources = Counter(train["metadata"][i]["source_dataset"] for i in positions(train_mask))
        record["training_sources"] = dict(sources)
        record["largest_source_fraction"] = max(sources.values()) / rule["antecedent_count"]
        record["training_examples"] = [train["rows"][i]["id"] for i in list(positions(train_mask))[:3]]
        val_mask = matches(rule["items"], validation["masks"])
        val_count = val_mask.bit_count()
        record["validation_matches"] = val_count
        record["validation_confidence"] = (val_mask & validation["class_masks"][rule["label"]]).bit_count() / val_count if val_count else None
        decoded.append(record)
    save_json(output / "decoded-rules.json", decoded)
    for name, expected in inputs.items():
        if sha(project / name) != expected:
            raise ValueError("Input changed during build: " + name)
    audit = {"input_sha256": inputs, "candidate_counts": candidate_counts, "selected_setting_id": best["id"],
             "rules": len(rules), "fallback": ROUTES[fallback], "environment": {"python": platform.python_version(), "numpy": np.__version__},
             "checks": {"test_data_read": False, "conventional_classifiers_fitted": False, "training_only_rule_statistics_and_cover_pruning": True,
                        "validation_selects_settings_only": True, "dependency_groups_disjoint": True},
             "output_sha256": {str(path.relative_to(output)): sha(path) for path in sorted(output.iterdir()) if path.is_file()}}
    save_json(output / "audit.json", audit)
    print(json.dumps({"selected": best["id"], "rules": len(rules), "validation": best["validation"]}, indent=2), flush=True)
    return audit


def verify(project=PROJECT):
    project = Path(project).resolve()
    output = project / "artifacts/arm/v1"
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    for root, field in ((project, "input_sha256"), (output, "output_sha256")):
        for relative, expected in audit[field].items():
            if sha(root / relative) != expected:
                raise ValueError("Checksum mismatch: " + relative)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    (verify if args.verify else build)()
