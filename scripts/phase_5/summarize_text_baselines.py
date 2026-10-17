"""Produce a plain-language local development comparison of text classifiers."""
from collections import Counter
import csv
import io
import json
from pathlib import Path
import pickle
import runpy

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]


def summarize(project=PROJECT):
    project = Path(project).resolve()
    api = runpy.run_path(str(project / "scripts/phase_5/train_text_baselines.py"))
    audit = api["verify"](project)
    source = project / "artifacts/classifiers/text-v1"
    data, _ = api["load_data"](project)
    selected = json.loads((source / "selected.json").read_text(encoding="utf-8"))
    grid = json.loads((source / "grid.json").read_text(encoding="utf-8"))
    diagnostics = json.loads((source / "diagnostics.json").read_text(encoding="utf-8"))
    checks = project / "artifacts/classifiers/checks-text-v1/verification.json"
    verification = json.loads(checks.read_text(encoding="utf-8"))
    if verification["source_audit_sha256"] != api["sha"](source / "audit.json"):
        raise ValueError("Verification belongs to another result")
    if verification["verifier_sha256"] != api["sha"](project / "scripts/phase_5/verify_text_baselines.py"):
        raise ValueError("Verifier changed")
    # Comparators are report-only; the fitting script never opens ARM files.
    arm = project / "artifacts/arm/v1"
    arm_audit = json.loads((arm / "audit.json").read_text(encoding="utf-8"))
    for name in ("diagnostics.json", "majority-baseline.json"):
        if api["sha"](arm / name) != arm_audit["output_sha256"][name]:
            raise ValueError("Changed ARM reference: " + name)
    arm_metrics = json.loads((arm / "diagnostics.json").read_text(encoding="utf-8"))["validation"]["overall"]
    majority = json.loads((arm / "majority-baseline.json").read_text(encoding="utf-8"))["validation"]
    columns = json.loads((project / "artifacts/features/v1/tfidf_columns.json").read_text(encoding="utf-8"))
    readable = {"LinearSVC": "SVM", "LogisticRegression": "Logistic regression", "ComplementNB": "Complement Naive Bayes"}
    leading = min(selected, key=lambda family: (-selected[family]["validation"]["macro_f1"], family))
    order = sorted(selected, key=lambda family: (-selected[family]["validation"]["macro_f1"], family))
    errors, controls, review, predictions = {}, {}, {}, {}
    error_counts = {}
    for family in order:
        record = selected[family]
        pred = np.load(source / "predictions" / (record["id"] + ".validation.npy"), allow_pickle=False)
        predictions[family] = pred
        errors[family], controls[family] = [], []
        counts = Counter()
        for row, meta, true, inferred in zip(data["validation"]["rows"], data["validation"]["metadata"], data["validation"]["y"], pred):
            if true != inferred:
                kind = api["ROUTES"][int(true)] + "->" + api["ROUTES"][int(inferred)]
                counts[kind] += 1
                if counts[kind] <= 5:
                    errors[family].append({"id": row["id"], "prompt": row["prompt"], "user_context": row["user_context"],
                                           "label_reason": row["label_reason"], "source": meta["source_dataset"],
                                           "true_route": row["route"], "predicted_route": api["ROUTES"][int(inferred)]})
            if meta.get("training_v1", {}).get("selection_reason") == "checked_supplied_evidence_counterpart":
                controls[family].append({"id": row["id"], "source": meta["source_dataset"], "true_route": row["route"],
                                         "predicted_route": api["ROUTES"][int(inferred)]})
        error_counts[family] = dict(counts)
        with (source / "models" / (record["id"] + ".pkl")).open("rb") as handle:
            model = pickle.load(handle)
        coefficient = model.feature_log_prob_ if family == "ComplementNB" else model.coef_
        review[family] = {}
        for code, route in enumerate(api["ROUTES"]):
            # Contrasts are within-model, relative to the other two classes.
            contrast = coefficient[code] - np.mean(np.delete(coefficient, code, axis=0), axis=0)
            top = sorted(range(len(columns)), key=lambda index: (-float(contrast[index]), index))[:12]
            word_top = sorted((i for i, name in enumerate(columns) if ":word:" in name), key=lambda index: (-float(contrast[index]), index))[:8]
            review[family][route] = {"top_contrastive_features": [{"feature": columns[i], "weight": float(contrast[i])} for i in top],
                                     "top_word_features": [{"feature": columns[i], "weight": float(contrast[i])} for i in word_top]}
    svm, lr, labels = predictions["LinearSVC"], predictions["LogisticRegression"], data["validation"]["y"]
    paired = {"both_correct": int(np.sum((svm == labels) & (lr == labels))),
              "only_svm_correct": int(np.sum((svm == labels) & (lr != labels))),
              "only_logistic_correct": int(np.sum((svm != labels) & (lr == labels))),
              "both_wrong": int(np.sum((svm != labels) & (lr != labels))), "predictions_differ": int(np.sum(svm != lr))}
    lines = ["# Step 4: learning routes from text", "", "These are validation results. The independent test set has not been opened.", "",
             "## What we did", "", "We trained three classifiers to choose direct, internet or RAG from the prompt and supplied context. Each used exactly the same TF-IDF features prepared earlier: word/phrase weights and short character fragments from both fields. We did not add mined patterns, route rules or metadata to these classifiers.",
             "Each classifier tried six settings. Its weights were learned from the 24,370 training examples. The 4,302 validation examples chose which settings to keep; they were never passed to fitting. All 18 candidates finished without an unresolved convergence problem.", "",
             "## Results", "", "Accuracy is the fraction of examples routed correctly. Macro F1 gives the three routes equal importance. Higher is better.", "",
             "| Approach | Accuracy | Macro F1 | Direct F1 | Internet F1 | RAG F1 |", "|---|---:|---:|---:|---:|---:|"]
    comparisons = [(readable[family], selected[family]["validation"]) for family in order] + [("Rules only (Step 3)", arm_metrics), ("Always direct", majority)]
    for name, result in comparisons:
        scores = result["per_route"]
        lines.append(f"| {name} | {result['accuracy']:.2%} | {result['macro_f1']:.4f} | {scores['direct']['f1-score']:.4f} | {scores['internet']['f1-score']:.4f} | {scores['rag']['f1-score']:.4f} |")
    best = selected[leading]["validation"]
    lines += ["", f"{readable[leading]} has the highest score in this comparison. SVM and logistic regression are very close: their predictions differ on {paired['predictions_differ']} validation rows; {paired['only_svm_correct']} are correct only for SVM and {paired['only_logistic_correct']} only for logistic regression. This does not establish a statistically reliable winner or choose the final project model.",
              f"Compared with rules alone, the leading text classifier improves macro F1 by {best['macro_f1'] - arm_metrics['macro_f1']:.4f} and accuracy by {(best['accuracy'] - arm_metrics['accuracy']) * 100:.2f} percentage points.", "",
              "## Did direct versus internet improve?", "", "The confusion below counts examples sent to the wrong one of those two routes.", "",
              "| Approach | Internet sent to direct | Direct sent to internet |", "|---|---:|---:|"]
    for name, result in comparisons[:-1]:
        matrix = result["confusion_matrix"]
        lines.append(f"| {name} | {matrix[1][0]} | {matrix[0][1]} |")
    lines += ["", "Full per-route precision, recall and confusion matrices remain in selected.json. This is still a three-way classifier; a two-stage RAG-then-direct/internet design was not tried in this step.", "",
              "## The difficult supplied-evidence checks", "", "These two validation examples ask about a document but already supply the needed evidence. Their correct route is direct. They help expose a model that reacts to document-style wording alone.", "",
              "| Approach | Controls correct |", "|---|---:|"]
    for family in order:
        correct = sum(row["true_route"] == row["predicted_route"] for row in controls[family])
        lines.append(f"| {readable[family]} | {correct}/{len(controls[family])} |")
    lines += ["| Rules only | 1/2 |", "", "Two checks are too few to prove reliable handling of supplied evidence. Source-specific document wording and the small control pool remain limitations even when overall RAG F1 is high.", "",
              "## What the models learned", "", "The following are influential word features for the leading model, relative to its other route scores. They are weighted text cues, not standalone if/then rules or sufficient policy conditions.", ""]
    for route in api["ROUTES"]:
        words = [row["feature"] for row in review[leading][route]["top_word_features"][:4]]
        lines.append(f"- {route}: " + "; ".join("`" + word + "`" for word in words) + ".")
    lines += ["", "The complete feature review includes character fragments. These are associations learned from this dataset; reviewing weights does not establish causal importance or genuine evidence-sufficiency understanding.", "",
              "## Settings kept", "", "Regularization controls how strongly the classifier resists large fitted weights; smaller C means stronger regularization. Naive Bayes alpha adds smoothing so rare features do not receive extreme estimates. Class balancing changes training loss weights; it does not add examples.", ""]
    for family in order:
        row = selected[family]
        lines.append(f"- {readable[family]}: `{json.dumps(row['parameters'], sort_keys=True)}`; training macro F1 {row['train']['macro_f1']:.4f}, validation {row['validation']['macro_f1']:.4f}; equal-group-weighted validation F1 {row['validation']['group_weighted_macro_f1']:.4f}.")
    lines += ["", "The fixed grid was C .1/1/10 with ordinary or balanced class weights for SVM/logistic regression; alpha .1/1/10 with or without complement-weight normalization for Naive Bayes. Exact ties favor stronger regularization/smoothing, then the ordinary option. No additional settings were added after seeing scores. Naive Bayes complement-weight normalization is separate from the TF-IDF normalization already applied to every input.",
              "Implementations: [LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html), [L2 logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html), and [ComplementNB](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.ComplementNB.html), using installed scikit-learn 1.9.1. LinearSVC uses one-versus-rest; logistic regression uses multinomial loss. Numerical libraries were limited to one thread. Models remained fitted to training only; there was no full-pool refit.", "",
              "## Checks, limitations and next step", "", "Five focused tests passed. The verifier reloaded all saved models, independently rebuilt their linear scores for every training/validation prediction, recomputed precision/recall/F1 from confusion counts, checked CSV alignment and verified the selected settings and frozen file hashes. Detailed checks are in artifacts/classifiers/checks-text-v1/verification.json.",
              "Validation has now selected settings and been inspected repeatedly during development. These scores can be optimistic; final independent testing remains later. Group weighting and source/context subgroup checks are descriptive diagnostics, not new independent evaluations. Existing model-derived labels, source wording, incomplete whole-document identities and scarce supplied-evidence controls still limit conclusions. No calibrated-probability or controlled-speed claim is made.",
              "This step establishes the text-only reference. Next, compare the same classifier families after adding mined patterns and route rules, with raw structural/singleton controls where needed to distinguish extra features from conjunction benefits. That work has not started.",
              "Models, the full 18-setting grid, predictions and diagnostics are in artifacts/classifiers/text-v1. This folder contains comparison.csv, grid.csv, feature-review.json, controls.json, errors.json and summary.json. Exact commands and the verifier's JSON-order correction are logged under docs/command-logs/step-4. No packages installed, no test evaluation, no commit or push. Stop for review.", ""]
    comparison_csv = io.StringIO(newline="")
    writer = csv.writer(comparison_csv, lineterminator="\n")
    writer.writerow(["approach", "validation_accuracy", "validation_macro_f1", "direct_f1", "internet_f1", "rag_f1"])
    for name, result in comparisons:
        writer.writerow([name, result["accuracy"], result["macro_f1"], *[result["per_route"][route]["f1-score"] for route in api["ROUTES"]]])
    grid_csv = io.StringIO(newline="")
    writer = csv.writer(grid_csv, lineterminator="\n")
    writer.writerow(["candidate", "status", "fit_seconds", "attempts", "train_macro_f1", "validation_macro_f1", "validation_accuracy"])
    for record in grid:
        writer.writerow([record["id"], record["status"], sum(a["fit_seconds"] for a in record["attempts"]), len(record["attempts"]),
                         record.get("train", {}).get("macro_f1"), record.get("validation", {}).get("macro_f1"), record.get("validation", {}).get("accuracy")])
    summary = {"source_audit_sha256": api["sha"](source / "audit.json"), "leading_text_family": leading,
               "selected": {family: {"id": r["id"], "parameters": r["parameters"], "validation": r["validation"]} for family, r in selected.items()},
               "arm_validation": arm_metrics, "majority_validation": majority, "svm_logistic_paired_validation": paired,
               "control_counts": {family: {"correct": sum(r["true_route"] == r["predicted_route"] for r in rows), "rows": len(rows)} for family, rows in controls.items()},
               "validation_error_counts": error_counts}
    payloads = {"report.md": ("\n".join(lines)).encode("utf-8"), "comparison.csv": comparison_csv.getvalue().encode("utf-8"), "grid.csv": grid_csv.getvalue().encode("utf-8")}
    for name, value in (("summary.json", summary), ("feature-review.json", review), ("controls.json", controls), ("errors.json", errors), ("subgroups.json", diagnostics)):
        payloads[name] = (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    output = project / "artifacts/classifiers/reports/text-v1"
    output.mkdir(parents=True, exist_ok=True)
    for name, value in payloads.items():
        path = output / name
        if path.exists() and path.read_bytes() != value:
            raise ValueError("Existing report differs: " + name)
        path.write_bytes(value)
    manifest = {"source_audit_sha256": api["sha"](source / "audit.json"), "reporter_sha256": api["sha"](Path(__file__)),
                "reference_sha256": {"artifacts/arm/v1/audit.json": api["sha"](arm / "audit.json"),
                                     "artifacts/arm/v1/diagnostics.json": api["sha"](arm / "diagnostics.json"),
                                     "artifacts/arm/v1/majority-baseline.json": api["sha"](arm / "majority-baseline.json"),
                                     "artifacts/classifiers/checks-text-v1/verification.json": api["sha"](checks)},
                "output_sha256": {name: api["sha"](output / name) for name in payloads}}
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing report manifest differs")
    api["save_json"](path, manifest)
    print(json.dumps({"leading": leading, "controls": summary["control_counts"], "paired": paired,
                      "validation_error_counts": error_counts}, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    summarize()
