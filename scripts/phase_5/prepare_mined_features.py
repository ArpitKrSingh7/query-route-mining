"""Training-only FIM condition selection and aligned auxiliary feature banks.

FIM selection takes transactions/groups, never target labels or validation data.
ARM reuses the prior development-selected bank. Every matrix is binary; the
classifier script normalizes each auxiliary union before appending frozen text.
"""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import runpy
import sqlite3
import time

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

PROJECT = Path(__file__).resolve().parents[2]
ARM = runpy.run_path(str(Path(__file__).with_name("build_route_rules.py")))
sha, save_json = ARM["sha"], ARM["save_json"]
matches, positions, vertical = ARM["matches"], ARM["positions"], ARM["vertical"]


def select_fim(database, masks, group_ids, vocabulary, config):
    """Deterministic frequency-ranked feature selection with no target argument."""
    n = len(group_ids)
    maximum = max(config["feature_counts"])
    implications = ARM["implied_items"](vocabulary)
    seen = {mask for mask in masks[1:] if mask}
    selected = []
    counters = Counter()
    start = time.monotonic()
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as source:
        source.execute("PRAGMA temp_store=FILE")
        cursor = source.execute("SELECT a,b,c,support FROM patterns WHERE b>0 AND support>=? ORDER BY support DESC,(CASE WHEN c=0 THEN 2 ELSE 3 END),a,b,c", (config["minimum_training_count"],))
        for a, b, c, count in cursor:
            counters["ranked_candidates_examined"] += 1
            items = tuple(item for item in (a, b, c) if item)
            if len(items) not in config["antecedent_lengths"]:
                continue
            if ARM["logically_redundant"](items, implications):
                counters["logical_pruned"] += 1
                continue
            if count > config["maximum_training_fraction"] * n:
                counters["too_prevalent"] += 1
                continue
            mask = matches(items, masks)
            if mask.bit_count() != count:
                raise ValueError("Pattern support differs from transactions")
            if mask in seen:
                counters["singleton_or_selected_equal_coverage"] += 1
                continue
            groups = len({group_ids[index] for index in positions(mask)})
            if groups < config["minimum_training_groups"]:
                counters["insufficient_groups"] += 1
                continue
            selected.append({"items": items, "training_count": count, "training_groups": groups, "origins": ["fim"]})
            seen.add(mask)
            if len(selected) == maximum:
                break
    if len(selected) != maximum:
        raise ValueError(f"Only {len(selected)} distinct eligible FIM conditions for requested {maximum}")
    counters["selected"] = len(selected)
    counters["elapsed_seconds"] = time.monotonic() - start
    counters["minimum_selected_training_count"] = min(row["training_count"] for row in selected)
    counters["maximum_selected_training_count"] = max(row["training_count"] for row in selected)
    return selected, dict(counters)


def union_conditions(banks, masks):
    """No validation/labels: collapse identical conditions and training coverage."""
    unique = {}
    for bank in banks:
        for entry in bank:
            items = tuple(entry["items"])
            if items not in unique:
                unique[items] = {**entry, "items": items, "origins": list(entry["origins"]), "alternatives": []}
            else:
                unique[items]["origins"] = sorted(set(unique[items]["origins"]) | set(entry["origins"]))
    by_mask, result = {}, []
    for items in sorted(unique, key=lambda key: (len(key), key)):
        entry = unique[items]
        cover = matches(items, masks)
        if cover in by_mask:
            previous = result[by_mask[cover]]
            previous["origins"] = sorted(set(previous["origins"]) | set(entry["origins"]))
            previous["alternatives"].append(list(items))
            continue
        by_mask[cover] = len(result)
        result.append(entry)
    return result


def binary_matrix(conditions, masks, rows):
    arrays = [np.fromiter(positions(matches(tuple(entry["items"]), masks)), dtype=np.int32) for entry in conditions]
    counts = np.array([len(array) for array in arrays], dtype=np.int64)
    indices = np.concatenate(arrays) if arrays else np.array([], dtype=np.int32)
    pointers = np.concatenate(([0], np.cumsum(counts)))
    matrix = sparse.csc_matrix((np.ones(len(indices), dtype=np.float32), indices, pointers), shape=(rows, len(conditions))).tocsr()
    matrix.sort_indices()
    return matrix


def append_auxiliary(text, binary, weight=1.):
    if text.shape[0] != binary.shape[0]:
        raise ValueError("Text/auxiliary row mismatch")
    auxiliary = normalize(binary.astype(np.float32), norm="l2", axis=1, copy=True)
    if weight != 1:
        auxiliary *= weight
    return sparse.hstack((text, auxiliary), format="csr", dtype=np.float32)


def build(project=PROJECT):
    project = Path(project).resolve()
    config_path = project / "scripts/phase_5/ablation_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = project / config["feature_artifact"]
    if output.exists():
        raise FileExistsError("Immutable feature version exists; use --verify")
    arm_audit = ARM["verify"](project)
    inputs = dict(arm_audit["input_sha256"])
    for relative in ("scripts/phase_5/prepare_mined_features.py", "scripts/phase_5/ablation_config.json", "artifacts/arm/v1/audit.json",
                     "artifacts/arm/v1/model.json", "scripts/phase_5/build_route_rules.py"):
        inputs[relative] = sha(project / relative)
    vocabulary = json.loads((project / "artifacts/features/v1/transaction_vocabulary.json").read_text(encoding="utf-8"))
    splits = {name: ARM["load_split"](project, name, len(vocabulary)) for name in ("train", "validation")}
    if {m["development_group_id"] for m in splits["train"]["metadata"]} & {m["development_group_id"] for m in splits["validation"]["metadata"]}:
        raise ValueError("Cross-split group")
    pattern_path = project / "artifacts/mining/v4/patterns-s25.sqlite"
    mining_audit = json.loads((project / "artifacts/mining/v4/audit.json").read_text(encoding="utf-8"))
    expected = mining_audit["output_sha256"][pattern_path.name]
    if sha(pattern_path) != expected:
        raise ValueError("Frozen FIM pool changed")
    inputs[str(pattern_path.relative_to(project)).replace("\\", "/")] = expected
    train = splits["train"]
    fim, selection_audit = select_fim(pattern_path, train["masks"], [m["development_group_id"] for m in train["metadata"]], vocabulary, config["fim"])
    model = json.loads((project / "artifacts/arm/v1/model.json").read_text(encoding="utf-8"))
    arm = [{"items": tuple(rule["items"]), "origins": ["arm"], "training_count": rule["antecedent_count"], "arm_rule_index": index}
           for index, rule in enumerate(model["rules"])]
    items = [{"items": (identifier,), "origins": ["raw_item"], "training_count": train["masks"][identifier].bit_count()}
             for identifier in sorted(vocabulary.values())]
    shape_ids = {identifier for text, identifier in vocabulary.items() if text.startswith("shape:")}
    shape = [entry for entry in items if entry["items"][0] in shape_ids]
    raw_items = union_conditions((items,), train["masks"])
    variants = {"text-shape": union_conditions((shape,), train["masks"]), "text-items": raw_items, "text-arm": arm}
    for count in config["fim"]["feature_counts"]:
        bank = fim[:count]
        variants[f"text-fim{count}"] = bank
        variants[f"text-both{count}"] = union_conditions((bank, arm), train["masks"])
        variants[f"text-items-fim{count}"] = union_conditions((raw_items, bank), train["masks"])
    if set(variants) != set(config["variants"]):
        raise ValueError("Variant definitions disagree with config")
    output.mkdir(parents=True)
    save_json(output / "config.json", config)
    save_json(output / "fim-selection.json", selection_audit)
    inverse = {identifier: text for text, identifier in vocabulary.items()}
    save_json(output / "fim-conditions.json", [{**row, "decoded": [inverse[item] for item in row["items"]]} for row in fim])
    summaries = {}
    for variant in config["variants"]:
        definitions = variants[variant]
        save_json(output / (variant + ".columns.json"), definitions)
        summaries[variant] = {"columns": len(definitions), "by_length": dict(Counter(len(entry["items"]) for entry in definitions))}
        for name, split in splits.items():
            matrix = binary_matrix(definitions, split["masks"], len(split["rows"]))
            sparse.save_npz(output / (variant + "." + name + ".npz"), matrix)
            summaries[variant][name] = {"rows": matrix.shape[0], "nnz": matrix.nnz, "zero_rows": int(np.sum(np.diff(matrix.indptr) == 0))}
        print(json.dumps({"variant": variant, **summaries[variant]}), flush=True)
    for relative, expected in inputs.items():
        if sha(project / relative) != expected:
            raise ValueError("Source changed during feature build: " + relative)
    audit = {"input_sha256": inputs, "variants": summaries, "fim_selection": selection_audit,
             "checks": {"fim_no_labels_or_validation_used": True, "arm_reuses_prior_development_selected_bank": True,
                        "test_data_read": False, "no_estimators_fitted": True},
             "output_sha256": {path.name: sha(path) for path in sorted(output.iterdir()) if path.is_file()}}
    save_json(output / "audit.json", audit)
    return audit


def verify(project=PROJECT):
    project = Path(project).resolve()
    config = json.loads((project / "scripts/phase_5/ablation_config.json").read_text(encoding="utf-8"))
    folder = project / config["feature_artifact"]
    audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    for root, field in ((project, "input_sha256"), (folder, "output_sha256")):
        for relative, expected in audit[field].items():
            if sha(root / relative) != expected:
                raise ValueError("Checksum mismatch: " + relative)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    (verify if args.verify else build)()
