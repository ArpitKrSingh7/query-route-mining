"""Compare nine frozen auxiliary feature variants with the same classifier grid."""
import argparse
import csv
import json
from pathlib import Path
import pickle
import runpy
import time

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[2]
BASE = runpy.run_path(str(Path(__file__).with_name("train_text_baselines.py")))
FEATURES = runpy.run_path(str(Path(__file__).with_name("prepare_mined_features.py")))
sha, save_json = BASE["sha"], BASE["save_json"]


def build(project=PROJECT):
    project = Path(project).resolve()
    output = project / "artifacts/ablations/classifiers-v1"
    if output.exists():
        raise FileExistsError("Immutable classifier version exists; use --verify")
    baseline_audit = BASE["verify"](project)
    feature_audit = FEATURES["verify"](project)
    feature_checks_path = project / "artifacts/ablations/checks-v1/features.json"
    feature_checks = json.loads(feature_checks_path.read_text(encoding="utf-8"))
    data, inputs = BASE["load_data"](project)
    config = json.loads((project / "scripts/phase_5/ablation_config.json").read_text(encoding="utf-8"))
    if feature_checks["source_audit_sha256"] != sha(project / config["feature_artifact"] / "audit.json") or feature_checks["verifier_sha256"] != sha(project / "scripts/phase_5/verify_mined_features.py"):
        raise ValueError("Feature verification is stale")
    classifier_config = json.loads((project / "scripts/phase_5/text_baseline_config.json").read_text(encoding="utf-8"))
    inputs.update(feature_audit["input_sha256"])
    inputs["artifacts/ablations/checks-v1/features.json"] = sha(feature_checks_path)
    inputs["scripts/phase_5/verify_mined_features.py"] = sha(project / "scripts/phase_5/verify_mined_features.py")
    for relative in ("scripts/phase_5/train_mined_ablations.py", "scripts/phase_5/train_text_baselines.py",
                     "scripts/phase_5/text_baseline_config.json", "artifacts/classifiers/text-v1/audit.json", config["feature_artifact"] + "/audit.json"):
        inputs[relative] = sha(project / relative)
    feature_folder = project / config["feature_artifact"]
    for name, expected in feature_audit["output_sha256"].items():
        inputs[str((feature_folder / name).relative_to(project)).replace("\\", "/")] = expected
    output.mkdir(parents=True)
    (output / "models").mkdir()
    (output / "predictions").mkdir()
    save_json(output / "config.json", config)
    save_json(output / "classifier-config.json", classifier_config)
    grid, selected, diagnostics = [], {}, {}
    for variant in config["variants"]:
        matrices = {name: FEATURES["append_auxiliary"](split["X"], sparse.load_npz(feature_folder / (variant + "." + name + ".npz")), config["auxiliary_block_weight"])
                    for name, split in data.items()}
        if any(not np.isfinite(matrix.data).all() or (matrix.data < 0).any() for matrix in matrices.values()):
            raise ValueError("Nonfinite or negative combined features")
        records = []
        for spec in BASE["candidates"](classifier_config):
            identifier = variant + "__" + spec["id"]
            print(json.dumps({"starting": identifier, "columns": matrices["train"].shape[1]}), flush=True)
            model, attempts = BASE["fit_candidate"](spec, classifier_config, matrices["train"], data["train"]["y"])
            record = {**spec, "id": identifier, "variant": variant, "columns": matrices["train"].shape[1],
                      "auxiliary_columns": matrices["train"].shape[1] - data["train"]["X"].shape[1],
                      "attempts": attempts, "status": "complete" if model is not None else "failed"}
            if model is not None:
                with (output / "models" / (identifier + ".pkl")).open("wb") as handle:
                    pickle.dump(model, handle, protocol=5)
                for name, split in data.items():
                    started = time.perf_counter()
                    with threadpool_limits(limits=classifier_config["thread_limit"]):
                        prediction = model.predict(matrices[name]).astype(np.int8)
                    record[name + "_predict_seconds"] = time.perf_counter() - started
                    np.save(output / "predictions" / (identifier + "." + name + ".npy"), prediction, allow_pickle=False)
                    record[name] = BASE["scores"](split["y"], prediction, split["group_weights"])
                record["estimator_parameters"] = model.get_params()
            records.append(record)
            grid.append(record)
            save_json(output / "grid.json", grid)
            print(json.dumps({"finished": identifier, "status": record["status"], "validation_macro_f1": record.get("validation", {}).get("macro_f1"),
                              "fit_seconds": sum(a["fit_seconds"] for a in attempts), "attempts": len(attempts)}), flush=True)
        selected[variant] = {family: BASE["select_best"](records, family) for family in classifier_config["families"]}
        diagnostics[variant] = {}
        for family, record in selected[variant].items():
            diagnostics[variant][family] = {}
            for name, split in data.items():
                prediction = np.load(output / "predictions" / (record["id"] + "." + name + ".npy"), allow_pickle=False)
                diagnostics[variant][family][name] = BASE["subgroup_scores"](split, prediction)
                with (output / (variant + "." + family + "." + name + ".csv")).open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle, lineterminator="\n")
                    writer.writerow(["row_index", "id", "true_route", "predicted_route"])
                    writer.writerows((i, row["id"], row["route"], BASE["ROUTES"][int(p)]) for i, (row, p) in enumerate(zip(split["rows"], prediction)))
        save_json(output / "selected.json", selected)
        save_json(output / "diagnostics.json", diagnostics)
        del matrices
    for relative, expected in inputs.items():
        if sha(project / relative) != expected:
            raise ValueError("Input changed during fitting: " + relative)
    audit = {"input_sha256": inputs, "baseline_audit_sha256": sha(project / "artifacts/classifiers/text-v1/audit.json"),
             "feature_audit_sha256": sha(feature_folder / "audit.json"), "requested_candidates": len(config["variants"]) * len(BASE["candidates"](classifier_config)),
             "completed_candidates": sum(r["status"] == "complete" for r in grid), "all_requested_candidates_complete": all(r["status"] == "complete" for r in grid),
             "selected_ids": {v: {f: r["id"] for f, r in families.items()} for v, families in selected.items()},
             "environment": baseline_audit["environment"], "checks": {"test_data_read": False, "training_only_fit": True, "same_classifier_grid_as_text": True,
                       "frozen_text_not_refitted_or_renormalized": True, "no_baseline_refit": True, "nonnegative_sparse_auxiliary_union": True},
             "output_sha256": {str(path.relative_to(output)).replace("\\", "/"): sha(path) for path in sorted(output.rglob("*")) if path.is_file()}}
    save_json(output / "audit.json", audit)
    print(json.dumps({variant: {family: row["validation"]["macro_f1"] for family, row in rows.items()} for variant, rows in selected.items()}, indent=2), flush=True)
    return audit


def verify(project=PROJECT):
    project = Path(project).resolve()
    folder = project / "artifacts/ablations/classifiers-v1"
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
