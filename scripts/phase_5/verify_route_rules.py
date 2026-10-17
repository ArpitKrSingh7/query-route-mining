"""Independently recount selected ARM rules horizontally and replay saved predictions."""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import random
import runpy
import sqlite3

import numpy as np
from scipy import sparse

PROJECT = Path(__file__).resolve().parents[2]


def verify(project=PROJECT):
    project = Path(project).resolve()
    api = runpy.run_path(str(project / "scripts/phase_5/build_route_rules.py"))
    audit = api["verify"](project)
    folder = project / "artifacts/arm/v1"
    model = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    vocabulary = json.loads((project / "artifacts/features/v1/transaction_vocabulary.json").read_text(encoding="utf-8"))
    routes = model["routes"]
    rules = model["rules"]
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    threshold = model["selected_setting"]["settings"]
    train = api["load_split"](project, "train", len(vocabulary))
    validation = api["load_split"](project, "validation", len(vocabulary))
    fallback = int(np.argmax(np.bincount(train["labels"], minlength=3)))
    assert routes[fallback] == model["fallback_route"]
    assert set(routes) == {"direct", "internet", "rag"}
    train_sets = [set(row) for row in train["transactions"]]
    validation_sets = [set(row) for row in validation["transactions"]]
    priorities = [(-r["confidence"], -r["joint"], len(r["items"]), tuple(r["items"]), r["label"]) for r in rules]
    assert priorities == sorted(priorities)
    remaining = set(range(len(train_sets)))
    recounts = []
    matrices = {name: sparse.load_npz(folder / (name + ".arm.npz")) for name in ("train", "validation")}
    for column, rule in enumerate(rules):
        items, label = set(rule["items"]), rule["label"]
        train_ids = [i for i, row in enumerate(train_sets) if items <= row]
        correct_ids = [i for i in train_ids if train["labels"][i] == label]
        group_count = len({train["metadata"][i]["development_group_id"] for i in correct_ids})
        n, joint = len(train_ids), len(correct_ids)
        confidence = joint / n
        lift = confidence / np.mean(train["labels"] == label)
        assert n == rule["antecedent_count"] and joint == rule["joint"] and group_count == rule["correct_groups"]
        assert abs(confidence - rule["confidence"]) < 1e-12 and abs(lift - rule["lift"]) < 1e-12
        assert joint >= threshold["min_joint_count"] and confidence >= threshold["min_confidence"]
        assert lift >= threshold["min_lift"] and group_count >= threshold["min_correct_groups"]
        assert remaining.intersection(correct_ids), "Retained rule has no newly correct training row"
        remaining.difference_update(train_ids)
        val_ids = [i for i, row in enumerate(validation_sets) if items <= row]
        assert matrices["train"].getcol(column).nonzero()[0].tolist() == train_ids
        assert matrices["validation"].getcol(column).nonzero()[0].tolist() == val_ids
        recounts.append({"rule_index": column, "training_count": n, "joint_count": joint, "correct_groups": group_count, "validation_count": len(val_ids)})
    for name, split, transactions in (("train", train, train_sets), ("validation", validation, validation_sets)):
        # Horizontal first-match interpreter does not call the vertical predictor.
        prediction, first = [], []
        item_sets = [set(rule["items"]) for rule in rules]
        for row in transactions:
            found = next((i for i, items in enumerate(item_sets) if items <= row), -1)
            first.append(found)
            prediction.append(fallback if found < 0 else rules[found]["label"])
        import csv
        with (folder / (name + ".predictions.csv")).open(encoding="utf-8", newline="") as handle:
            saved = list(csv.DictReader(handle))
        assert prediction == [routes.index(row["predicted_route"]) for row in saved]
        assert first == [int(row["first_rule_index"]) for row in saved]
        assert [r["id"] for r in saved] == [r["id"] for r in split["rows"]]
        matrix = matrices[name]
        assert matrix.shape == (len(split["rows"]), len(rules))
        assert np.all(matrix.data == 1) and matrix.has_canonical_format
    grid = json.loads((folder / "validation-grid.json").read_text(encoding="utf-8"))
    assert len(grid) == len(config["min_joint_counts"]) * len(config["min_confidences"]) * len(config["min_lifts"]) * len(config["min_correct_groups"])
    best = sorted(grid, key=lambda r: (-r["validation"]["macro_f1"], r["rules"], -r["settings"]["min_joint_count"],
                                     -r["settings"]["min_confidence"], -r["settings"]["min_lift"], -r["settings"]["min_correct_groups"]))[0]
    assert best["id"] == model["selected_setting"]["id"] == audit["selected_setting_id"]
    # Independently check a deterministic sample of pre-cover candidates too.
    with closing(sqlite3.connect(folder / "candidates.sqlite")) as connection:
        count = connection.execute("SELECT COUNT(*) FROM rules").fetchone()[0]
        assert count == audit["candidate_counts"]["candidate_rules"]
        indices = sorted(random.Random(301).sample(range(count), min(64, count)))
        selected_indices = set(indices)
        for offset, record in enumerate(connection.execute("SELECT * FROM rules ORDER BY a,b,c,label")):
            if offset not in selected_indices:
                continue
            a, b, c, label, n, joint, groups, confidence, lift = record
            items = {item for item in (a, b, c) if item}
            covered = [i for i, row in enumerate(train_sets) if items <= row]
            correct = [i for i in covered if train["labels"][i] == label]
            assert len(covered) == n and len(correct) == joint
            assert len({train["metadata"][i]["development_group_id"] for i in correct}) == groups
            assert abs(joint / n - confidence) < 1e-12
            assert abs(confidence / np.mean(train["labels"] == label) - lift) < 1e-12
    result = {"source_audit_sha256": api["sha"](folder / "audit.json"), "verifier_sha256": api["sha"](Path(__file__)),
              "all_selected_rules_horizontally_recounted": len(recounts), "candidate_rules_horizontally_sampled": len(indices),
              "all_indicator_columns_horizontally_checked": True, "all_predictions_horizontally_replayed": True,
              "selected_setting_is_grid_winner": True, "input_output_hashes_verified": True,
              "selected_rule_recounts": recounts}
    output = project / "artifacts/arm/checks-v1/verification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and json.loads(output.read_text(encoding="utf-8")) != result:
        raise ValueError("Existing verification differs")
    api["save_json"](output, result)
    print(json.dumps({key: value for key, value in result.items() if key != "selected_rule_recounts"}, indent=2))
    return result


if __name__ == "__main__":
    verify()
