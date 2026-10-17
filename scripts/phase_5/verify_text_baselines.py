"""Verify classifier artifacts, every candidate's predictions and selected metrics."""
import csv
import json
from pathlib import Path
import pickle
import runpy

import numpy as np
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[2]


def independent_metrics(labels, prediction):
    matrix = np.zeros((3, 3), dtype=np.int64)
    for true, pred in zip(labels, prediction):
        matrix[int(true), int(pred)] += 1
    per_route = []
    for route in range(3):
        tp = int(matrix[route, route])
        actual, predicted = int(matrix[route].sum()), int(matrix[:, route].sum())
        precision = tp / predicted if predicted else 0.
        recall = tp / actual if actual else 0.
        f1 = 2 * tp / (actual + predicted) if actual + predicted else 0.
        per_route.append((precision, recall, f1))
    return matrix.tolist(), float(np.trace(matrix) / matrix.sum()), float(np.mean([r[2] for r in per_route])), per_route


def verify(project=PROJECT):
    project = Path(project).resolve()
    api = runpy.run_path(str(project / "scripts/phase_5/train_text_baselines.py"))
    audit = api["verify"](project)
    data, _ = api["load_data"](project)
    folder = project / "artifacts/classifiers/text-v1"
    grid = json.loads((folder / "grid.json").read_text(encoding="utf-8"))
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    original_config = json.loads((project / "scripts/phase_5/text_baseline_config.json").read_text(encoding="utf-8"))
    assert config == original_config
    # save_json sorts object keys. Preserve the declared fit order from the
    # checksummed original rather than alphabetically reordered cached families.
    declared = api["candidates"](original_config)
    assert [r["id"] for r in grid] == [r["id"] for r in declared]
    selected = json.loads((folder / "selected.json").read_text(encoding="utf-8"))
    checked, scores_checked = 0, 0
    for record in grid:
        if record["status"] != "complete":
            continue
        assert record["attempts"][-1]["converged"] and record["attempts"][-1]["error"] is None
        assert not any(w["category"] == "ConvergenceWarning" for w in record["attempts"][-1]["warnings"])
        # Load only our own files after verify() has checked their hashes.
        with (folder / "models" / (record["id"] + ".pkl")).open("rb") as handle:
            model = pickle.load(handle)
        assert model.n_features_in_ == audit["feature_columns"]
        assert model.classes_.tolist() == [0, 1, 2]
        for name, split in data.items():
            saved = np.load(folder / "predictions" / (record["id"] + "." + name + ".npy"), allow_pickle=False)
            with threadpool_limits(limits=1):
                replay = model.predict(split["X"])
                # A separate score expression verifies all predictions. Avoid
                # .predict/decision_function and chunk into bounded dense Nx3.
                manual = []
                coefficient = model.feature_log_prob_ if record["family"] == "ComplementNB" else model.coef_
                intercept = 0 if record["family"] == "ComplementNB" else model.intercept_
                for begin in range(0, len(split["y"]), 1024):
                    logits = np.asarray(split["X"][begin:begin + 1024] @ coefficient.T) + intercept
                    manual.extend(model.classes_[np.argmax(logits, axis=1)].tolist())
            np.testing.assert_array_equal(saved, replay)
            np.testing.assert_array_equal(saved, manual)
            matrix, accuracy, macro, per_route = independent_metrics(split["y"], saved)
            assert matrix == record[name]["confusion_matrix"]
            assert abs(accuracy - record[name]["accuracy"]) < 1e-12
            assert abs(macro - record[name]["macro_f1"]) < 1e-12
            for route, (precision, recall, f1) in zip(api["ROUTES"], per_route):
                expected = record[name]["per_route"][route]
                assert abs(precision - expected["precision"]) < 1e-12
                assert abs(recall - expected["recall"]) < 1e-12
                assert abs(f1 - expected["f1-score"]) < 1e-12
            checked += len(saved)
            scores_checked += 1
        assert model.get_params() == record["estimator_parameters"]
    for family, record in selected.items():
        # Independent tie ordering (not select_best()).
        complete = [r for r in grid if r["family"] == family and r["status"] == "complete"]
        highest = max(r["validation"]["macro_f1"] for r in complete)
        tied = [r for r in complete if r["validation"]["macro_f1"] == highest]
        if family == "ComplementNB":
            expected = sorted(tied, key=lambda r: (-r["parameters"]["alpha"], r["parameters"]["norm"], r["id"]))[0]
        else:
            expected = sorted(tied, key=lambda r: (r["parameters"]["C"], r["parameters"]["class_weight"] is not None, r["id"]))[0]
        assert expected["id"] == record["id"] == audit["selected_ids"][family]
        for name, split in data.items():
            with (folder / (family + "." + name + ".predictions.csv")).open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            expected_predictions = np.load(folder / "predictions" / (record["id"] + "." + name + ".npy"), allow_pickle=False)
            assert len(rows) == len(split["y"])
            for i, (row, source, pred) in enumerate(zip(rows, split["rows"], expected_predictions)):
                assert int(row["row_index"]) == i and row["id"] == source["id"]
                assert row["true_route"] == source["route"] and row["predicted_route"] == api["ROUTES"][int(pred)]
    result = {"source_audit_sha256": api["sha"](folder / "audit.json"), "verifier_sha256": api["sha"](Path(__file__)),
              "requested_candidates": len(grid), "completed_candidates": audit["completed_candidates"],
              "all_requested_candidates_complete": audit["all_requested_candidates_complete"],
              "prediction_values_independently_replayed": checked, "candidate_split_metric_sets_independently_checked": scores_checked,
              "serialized_model_predictions_replayed": True, "manual_linear_scores_match_all_predictions": True,
              "selected_models_match_validation_and_tie_policy": True, "selected_csv_alignment_checked": True,
              "input_output_hashes_verified": True}
    output = project / "artifacts/classifiers/checks-text-v1/verification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and json.loads(output.read_text(encoding="utf-8")) != result:
        raise ValueError("Existing verification differs")
    api["save_json"](output, result)
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    verify()
