"""Replay all saved ablation predictions with independently normalized linear scores."""
import csv
import json
from pathlib import Path
import pickle
import runpy

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[2]


def verify(project=PROJECT):
    project = Path(project).resolve()
    api = runpy.run_path(str(project / "scripts/phase_5/train_mined_ablations.py"))
    metric_api = runpy.run_path(str(project / "scripts/phase_5/verify_text_baselines.py"))
    audit = api["verify"](project)
    folder = project / "artifacts/ablations/classifiers-v1"
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    classifier_config = json.loads((project / "scripts/phase_5/text_baseline_config.json").read_text(encoding="utf-8"))
    grid = json.loads((folder / "grid.json").read_text(encoding="utf-8"))
    selected = json.loads((folder / "selected.json").read_text(encoding="utf-8"))
    data, _ = api["BASE"]["load_data"](project)
    width = data["train"]["X"].shape[1]
    expected = [v + "__" + spec["id"] for v in config["variants"] for spec in api["BASE"]["candidates"](classifier_config)]
    assert [r["id"] for r in grid] == expected
    feature_folder = project / config["feature_artifact"]
    checked = metric_sets = 0
    for variant in config["variants"]:
        binaries = {name: sparse.load_npz(feature_folder / (variant + "." + name + ".npz")) for name in data}
        matrices = {name: api["FEATURES"]["append_auxiliary"](split["X"], binaries[name], config["auxiliary_block_weight"]) for name, split in data.items()}
        # Independently compute row denominators from binary column counts.
        denominators = {name: np.sqrt(np.diff(matrix.indptr).astype(np.float64)) for name, matrix in binaries.items()}
        for denominator in denominators.values():
            denominator[denominator == 0] = 1
        records = [row for row in grid if row["variant"] == variant]
        for record in records:
            if record["status"] != "complete":
                continue
            assert record["attempts"][-1]["converged"] and not record["attempts"][-1]["error"]
            with (folder / "models" / (record["id"] + ".pkl")).open("rb") as handle:
                model = pickle.load(handle)
            assert type(model).__name__ == record["family"]
            assert model.get_params() == record["estimator_parameters"]
            assert all(model.get_params()[key] == value for key, value in record["parameters"].items())
            assert model.classes_.tolist() == [0, 1, 2] and model.n_features_in_ == matrices["train"].shape[1] == record["columns"]
            coefficient = model.feature_log_prob_ if record["family"] == "ComplementNB" else model.coef_
            intercept = 0 if record["family"] == "ComplementNB" else model.intercept_
            assert np.isfinite(coefficient).all()
            for name, split in data.items():
                saved = np.load(folder / "predictions" / (record["id"] + "." + name + ".npy"), allow_pickle=False)
                with threadpool_limits(limits=1):
                    replay = model.predict(matrices[name])
                    # This does not use the auxiliary normalization/hstack helper.
                    raw = np.asarray(split["X"] @ coefficient[:, :width].T)
                    addition = np.asarray(binaries[name] @ coefficient[:, width:].T)
                    raw += addition * (config["auxiliary_block_weight"] / denominators[name])[:, None]
                    manual = model.classes_[np.argmax(raw + intercept, axis=1)]
                np.testing.assert_array_equal(saved, replay)
                np.testing.assert_array_equal(saved, manual)
                matrix, accuracy, macro, per_route = metric_api["independent_metrics"](split["y"], saved)
                assert matrix == record[name]["confusion_matrix"]
                assert abs(accuracy - record[name]["accuracy"]) < 1e-12 and abs(macro - record[name]["macro_f1"]) < 1e-12
                for route, (precision, recall, f1) in zip(api["BASE"]["ROUTES"], per_route):
                    score = record[name]["per_route"][route]
                    assert abs(precision - score["precision"]) < 1e-12 and abs(recall - score["recall"]) < 1e-12 and abs(f1 - score["f1-score"]) < 1e-12
                checked += len(saved)
                metric_sets += 1
        for family in classifier_config["families"]:
            chosen = selected[variant][family]
            valid = [r for r in records if r["family"] == family and r["status"] == "complete"]
            highest = max(r["validation"]["macro_f1"] for r in valid)
            tied = [r for r in valid if r["validation"]["macro_f1"] == highest]
            if family == "ComplementNB":
                winner = min(tied, key=lambda r: (-r["parameters"]["alpha"], r["parameters"]["norm"], r["id"]))
            else:
                winner = min(tied, key=lambda r: (r["parameters"]["C"], r["parameters"]["class_weight"] is not None, r["id"]))
            assert winner["id"] == chosen["id"] == audit["selected_ids"][variant][family]
            for name, split in data.items():
                with (folder / (variant + "." + family + "." + name + ".csv")).open(encoding="utf-8", newline="") as handle:
                    rows = list(csv.DictReader(handle))
                saved = np.load(folder / "predictions" / (chosen["id"] + "." + name + ".npy"), allow_pickle=False)
                assert len(rows) == len(saved) == len(split["rows"])
                for i, (row, source, pred) in enumerate(zip(rows, split["rows"], saved)):
                    assert int(row["row_index"]) == i and row["id"] == source["id"] and row["true_route"] == source["route"]
                    assert row["predicted_route"] == api["BASE"]["ROUTES"][int(pred)]
        print(json.dumps({"verified": variant, "candidates": len(records)}), flush=True)
        del matrices, binaries
    result = {"source_audit_sha256": api["sha"](folder / "audit.json"), "verifier_sha256": api["sha"](Path(__file__)),
              "requested_candidates": len(grid), "completed_candidates": audit["completed_candidates"],
              "all_requested_candidates_complete": audit["all_requested_candidates_complete"],
              "prediction_values_independently_checked": checked, "metric_sets_independently_checked": metric_sets,
              "independent_raw_scores_and_auxiliary_normalization_match": True, "serialized_models_replayed": True,
              "selected_csv_alignment_and_tie_policy_checked": True, "input_output_hashes_verified": True}
    output = project / "artifacts/ablations/checks-v1/classifiers.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and json.loads(output.read_text(encoding="utf-8")) != result:
        raise ValueError("Existing verification differs")
    api["save_json"](output, result)
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    verify()
