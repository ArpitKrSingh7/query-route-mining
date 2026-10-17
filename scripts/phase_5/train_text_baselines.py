"""Fit fixed text-only classifier grids on training; select per-family on validation.

No transactions, mined rules, test data or vocabulary fitting enter this module.
Only frozen TF-IDF columns enter estimator.fit; IDs/metadata are audit inputs.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import pickle
import platform
import time
import warnings

import numpy as np
from scipy import sparse
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_info, threadpool_limits

PROJECT = Path(__file__).resolve().parents[2]
ROUTES = ("direct", "internet", "rag")


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def candidates(config):
    result = []
    for family, settings in config["families"].items():
        if family in ("LinearSVC", "LogisticRegression"):
            for c, weight in product(settings["C"], settings["class_weight"]):
                result.append({"id": f"{family}-C{c}-w{weight or 'none'}", "family": family,
                               "parameters": {"C": c, "class_weight": weight}})
        elif family == "ComplementNB":
            for alpha, norm in product(settings["alpha"], settings["norm"]):
                result.append({"id": f"{family}-a{alpha}-n{int(norm)}", "family": family,
                               "parameters": {"alpha": alpha, "norm": norm}})
        else:
            raise ValueError("Unknown classifier family")
    if len({row["id"] for row in result}) != len(result):
        raise ValueError("Duplicate candidate identifiers")
    return result


def estimator(spec, config, iteration_multiplier=1):
    family, parameters = spec["family"], spec["parameters"]
    fixed = config["families"][family]
    if family == "LinearSVC":
        return LinearSVC(**parameters, penalty="l2", loss="squared_hinge", dual="auto", multi_class="ovr",
                         tol=fixed["tol"], max_iter=fixed["max_iter"] * iteration_multiplier,
                         random_state=config["random_state"])
    if family == "LogisticRegression":
        return LogisticRegression(**parameters, l1_ratio=fixed["l1_ratio"], solver=fixed["solver"],
                                  tol=fixed["tol"], max_iter=fixed["max_iter"] * iteration_multiplier,
                                  random_state=config["random_state"])
    if family == "ComplementNB":
        return ComplementNB(**parameters)
    raise ValueError(family)


def fit_candidate(spec, config, x_train, y_train):
    """Accept training data only. Iteration retries do not change the parameter grid."""
    attempts = []
    for multiplier in (1, 5):
        model = estimator(spec, config, multiplier)
        start = time.perf_counter()
        caught = []
        error = None
        try:
            with threadpool_limits(limits=config["thread_limit"]), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(x_train, y_train)
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        record = {"iteration_multiplier": multiplier, "fit_seconds": time.perf_counter() - start,
                  "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
                  "converged": converged and error is None, "error": error,
                  "iterations": np.asarray(getattr(model, "n_iter_", [])).tolist()}
        attempts.append(record)
        if error:
            return None, attempts
        if converged:
            return model, attempts
    return None, attempts


def scores(labels, predictions, weights=None):
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    result = {"rows": len(labels), "accuracy": float(np.mean(labels == predictions)),
              "macro_f1": float(f1_score(labels, predictions, labels=[0, 1, 2], average="macro", zero_division=0)),
              "per_route": classification_report(labels, predictions, labels=[0, 1, 2], target_names=ROUTES, zero_division=0, output_dict=True),
              "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1, 2]).tolist()}
    if weights is not None:
        result["group_weighted_macro_f1"] = float(f1_score(labels, predictions, labels=[0, 1, 2], average="macro", zero_division=0, sample_weight=weights))
    return result


def select_best(results, family):
    eligible = [r for r in results if r["family"] == family and r["status"] == "complete"]
    if not eligible:
        raise ValueError("No converged candidate for " + family)
    def key(row):
        parameters = row["parameters"]
        if family == "ComplementNB":
            tie = (-parameters["alpha"], parameters["norm"])
        else:
            tie = (parameters["C"], parameters["class_weight"] is not None)
        return (-row["validation"]["macro_f1"], *tie, row["id"])
    return min(eligible, key=key)


def load_data(project=PROJECT):
    project = Path(project).resolve()
    source = project / "artifacts/features/v1"
    path = source / "audit.json"
    audit = json.loads(path.read_text(encoding="utf-8"))
    if audit["target_codes"] != {route: i for i, route in enumerate(ROUTES)}:
        raise ValueError("Unexpected route codes")
    inputs = {"artifacts/features/v1/audit.json": sha(path)}
    for relative, expected in audit["input_sha256"].items():
        if sha(project / relative) != expected:
            raise ValueError("Changed feature source input: " + relative)
        inputs[relative] = expected
    data = {}
    for name in ("train", "validation"):
        required = (name + ".tfidf.npz", name + ".targets.npy", name + ".rows.csv", "tfidf_columns.json", "config.json")
        for relative in required:
            expected = audit["output_sha256"][relative]
            if sha(source / relative) != expected:
                raise ValueError("Changed feature output: " + relative)
            inputs[str((source / relative).relative_to(project)).replace("\\", "/")] = expected
        matrix = sparse.load_npz(source / (name + ".tfidf.npz"))
        labels = np.load(source / (name + ".targets.npy"), allow_pickle=False)
        with (project / "data/development/v1" / (name + ".csv")).open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        metadata = [json.loads(line) for line in (project / "data/development/v1" / (name + ".metadata.jsonl")).read_text(encoding="utf-8").splitlines()]
        with (source / (name + ".rows.csv")).open(encoding="utf-8", newline="") as handle:
            alignment = list(csv.DictReader(handle))
        if not matrix.shape[0] == len(labels) == len(rows) == len(metadata) == len(alignment):
            raise ValueError("Row count mismatch")
        for i, (row, meta, aligned, label) in enumerate(zip(rows, metadata, alignment, labels)):
            if row["id"] != meta["id"] or row["id"] != aligned["id"] or int(aligned["row_index"]) != i or ROUTES[int(label)] != row["route"]:
                raise ValueError("Row/target alignment mismatch")
        if not sparse.isspmatrix_csr(matrix) or not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
            raise ValueError("Expected finite, nonnegative CSR features")
        group_sizes = Counter(row["development_group_id"] for row in metadata)
        data[name] = {"X": matrix, "y": labels, "rows": rows, "metadata": metadata,
                      "group_weights": np.array([1 / group_sizes[row["development_group_id"]] for row in metadata])}
    if data["train"]["X"].shape[1] != data["validation"]["X"].shape[1]:
        raise ValueError("Feature width mismatch")
    if {r["development_group_id"] for r in data["train"]["metadata"]} & {r["development_group_id"] for r in data["validation"]["metadata"]}:
        raise ValueError("Dependency group crosses split")
    return data, inputs


def subgroup_scores(split, predictions):
    groups = defaultdict(list)
    for i, (row, meta) in enumerate(zip(split["rows"], split["metadata"])):
        groups["source/" + meta["source_dataset"]].append(i)
        groups["context/" + ("present" if row["user_context"].strip() else "empty")].append(i)
        if meta.get("training_v1", {}).get("selection_reason") == "checked_supplied_evidence_counterpart":
            groups["supplied_evidence_controls"].append(i)
    return {name: scores(split["y"][indices], predictions[indices]) for name, indices in sorted(groups.items())}


def build(project=PROJECT):
    project = Path(project).resolve()
    output = project / "artifacts/classifiers/text-v1"
    if output.exists():
        raise FileExistsError("Immutable output exists; use --verify or create a new version")
    config_path = project / "scripts/phase_5/text_baseline_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data, inputs = load_data(project)
    inputs["scripts/phase_5/text_baseline_config.json"] = sha(config_path)
    inputs["scripts/phase_5/train_text_baselines.py"] = sha(project / "scripts/phase_5/train_text_baselines.py")
    output.mkdir(parents=True)
    (output / "models").mkdir()
    (output / "predictions").mkdir()
    save_json(output / "config.json", config)
    results = []
    for spec in candidates(config):
        print(json.dumps({"starting": spec["id"]}), flush=True)
        model, attempts = fit_candidate(spec, config, data["train"]["X"], data["train"]["y"])
        record = {**spec, "attempts": attempts, "status": "complete" if model is not None else "failed"}
        if model is not None:
            with (output / "models" / (spec["id"] + ".pkl")).open("wb") as handle:
                pickle.dump(model, handle, protocol=5)
            for name, split in data.items():
                started = time.perf_counter()
                with threadpool_limits(limits=config["thread_limit"]):
                    prediction = model.predict(split["X"]).astype(np.int8)
                record[name + "_predict_seconds"] = time.perf_counter() - started
                np.save(output / "predictions" / (spec["id"] + "." + name + ".npy"), prediction, allow_pickle=False)
                record[name] = scores(split["y"], prediction, split["group_weights"])
            record["estimator_parameters"] = model.get_params()
        results.append(record)
        save_json(output / "grid.json", results)
        print(json.dumps({"finished": spec["id"], "status": record["status"], "fit_seconds": sum(a["fit_seconds"] for a in attempts),
                          "validation_macro_f1": record.get("validation", {}).get("macro_f1"), "attempts": len(attempts)}), flush=True)
    selected = {family: select_best(results, family) for family in config["families"]}
    save_json(output / "selected.json", selected)
    diagnostics = {}
    for family, result in selected.items():
        diagnostics[family] = {}
        for name, split in data.items():
            prediction = np.load(output / "predictions" / (result["id"] + "." + name + ".npy"), allow_pickle=False)
            diagnostics[family][name] = subgroup_scores(split, prediction)
            with (output / (family + "." + name + ".predictions.csv")).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(["row_index", "id", "true_route", "predicted_route"])
                writer.writerows((i, row["id"], row["route"], ROUTES[int(p)]) for i, (row, p) in enumerate(zip(split["rows"], prediction)))
    save_json(output / "diagnostics.json", diagnostics)
    for relative, expected in inputs.items():
        if sha(project / relative) != expected:
            raise ValueError("Input changed during fitting: " + relative)
    audit = {"version": config["version"], "input_sha256": inputs, "feature_columns": data["train"]["X"].shape[1],
             "rows": {name: len(split["y"]) for name, split in data.items()}, "routes": ROUTES,
             "selected_ids": {family: record["id"] for family, record in selected.items()},
             "requested_candidates": len(candidates(config)), "completed_candidates": sum(r["status"] == "complete" for r in results),
             "all_requested_candidates_complete": all(r["status"] == "complete" for r in results),
             "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__, "threadpools": threadpool_info()},
             "checks": {"training_only_estimator_fit": True, "frozen_tfidf_reused_without_refit": True,
                        "validation_selection_only": True, "dependency_groups_disjoint": True, "test_data_read": False, "mined_features_used": False},
             "output_sha256": {str(path.relative_to(output)).replace("\\", "/"): sha(path) for path in sorted(output.rglob("*")) if path.is_file()}}
    save_json(output / "audit.json", audit)
    print(json.dumps({family: {"id": record["id"], "validation_macro_f1": record["validation"]["macro_f1"], "validation_accuracy": record["validation"]["accuracy"]}
                      for family, record in selected.items()}, indent=2), flush=True)
    return audit


def verify(project=PROJECT):
    project = Path(project).resolve()
    folder = project / "artifacts/classifiers/text-v1"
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
