"""Plain-language validation comparison of text, raw controls and mined indicators."""
from collections import Counter
import csv
import io
import json
from pathlib import Path
import runpy

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
NAMES = {
    "text-only": "Text only", "text-shape": "Text + context/length cues", "text-items": "Text + individual items",
    "text-fim1000": "Text + 1,000 patterns", "text-fim5000": "Text + 5,000 patterns", "text-arm": "Text + rule conditions",
    "text-both1000": "Text + 1,000 patterns + rule conditions", "text-both5000": "Text + 5,000 patterns + rule conditions",
    "text-items-fim1000": "Text + individual items + 1,000 patterns", "text-items-fim5000": "Text + individual items + 5,000 patterns"
}
FAMILIES = ("LinearSVC", "LogisticRegression", "ComplementNB")
LABELS = {"LinearSVC": "SVM", "LogisticRegression": "Logistic regression", "ComplementNB": "Complement Naive Bayes"}


def summarize(project=PROJECT):
    project = Path(project).resolve()
    api = runpy.run_path(str(project / "scripts/phase_5/train_mined_ablations.py"))
    audit = api["verify"](project)
    folder = project / "artifacts/ablations/classifiers-v1"
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    feature_folder = project / config["feature_artifact"]
    feature_audit = api["FEATURES"]["verify"](project)
    api["BASE"]["verify"](project)
    references = {}
    for name, script, source in (("features", "verify_mined_features.py", feature_folder), ("classifiers", "verify_mined_ablations.py", folder)):
        path = project / ("artifacts/ablations/checks-v1/" + name + ".json")
        check = json.loads(path.read_text(encoding="utf-8"))
        if check["source_audit_sha256"] != api["sha"](source / "audit.json") or check["verifier_sha256"] != api["sha"](project / "scripts/phase_5" / script):
            raise ValueError("Verification is stale: " + name)
        references[str(path.relative_to(project)).replace("\\", "/")] = api["sha"](path)
    baseline_folder = project / "artifacts/classifiers/text-v1"
    baseline = json.loads((baseline_folder / "selected.json").read_text(encoding="utf-8"))
    baseline_diagnostics = json.loads((baseline_folder / "diagnostics.json").read_text(encoding="utf-8"))
    for name in ("audit.json", "selected.json", "diagnostics.json"):
        relative = str((baseline_folder / name).relative_to(project)).replace("\\", "/")
        references[relative] = api["sha"](baseline_folder / name)
    selected = json.loads((folder / "selected.json").read_text(encoding="utf-8"))
    diagnostics = json.loads((folder / "diagnostics.json").read_text(encoding="utf-8"))
    grid = json.loads((folder / "grid.json").read_text(encoding="utf-8"))
    all_models = {"text-only": baseline, **selected}
    best = {}
    for family in FAMILIES:
        variant = min(all_models, key=lambda v: (-all_models[v][family]["validation"]["macro_f1"], v != "text-only",
                                                 all_models[v][family].get("auxiliary_columns", 0), v))
        best[family] = {"variant": variant, "model": all_models[variant][family]}
    leader_family = min(best, key=lambda f: (-best[f]["model"]["validation"]["macro_f1"], best[f]["variant"] != "text-only",
                                           best[f]["model"].get("auxiliary_columns", 0), f))
    leader = best[leader_family]
    data, _ = api["BASE"]["load_data"](project)
    split = data["validation"]
    leader_source = baseline_folder if leader["variant"] == "text-only" else folder
    prediction = np.load(leader_source / "predictions" / (leader["model"]["id"] + ".validation.npy"), allow_pickle=False)
    base_prediction = np.load(baseline_folder / "predictions" / (baseline[leader_family]["id"] + ".validation.npy"), allow_pickle=False)
    paired = {"newly_correct": int(np.sum((prediction == split["y"]) & (base_prediction != split["y"]))),
              "newly_wrong": int(np.sum((prediction != split["y"]) & (base_prediction == split["y"]))),
              "predictions_differ": int(np.sum(prediction != base_prediction))}
    errors, counts, controls = [], Counter(), []
    for row, meta, true, pred in zip(split["rows"], split["metadata"], split["y"], prediction):
        if true != pred:
            key = api["BASE"]["ROUTES"][int(true)] + "->" + api["BASE"]["ROUTES"][int(pred)]
            counts[key] += 1
            if counts[key] <= 5:
                errors.append({"id": row["id"], "prompt": row["prompt"], "user_context": row["user_context"], "label_reason": row["label_reason"],
                               "source": meta["source_dataset"], "true_route": row["route"], "predicted_route": api["BASE"]["ROUTES"][int(pred)]})
        if meta.get("training_v1", {}).get("selection_reason") == "checked_supplied_evidence_counterpart":
            controls.append({"id": row["id"], "source": meta["source_dataset"], "true_route": row["route"], "predicted_route": api["BASE"]["ROUTES"][int(pred)]})
    changes = {family: {str(count): selected[f"text-items-fim{count}"][family]["validation"]["macro_f1"] - selected["text-items"][family]["validation"]["macro_f1"]
                       for count in config["fim"]["feature_counts"]} for family in FAMILIES}
    variant_order = ["text-only", *config["variants"]]
    lines = ["# Step 5: do mined patterns help the classifiers?", "", "Validation results only. The independent test set remains sealed.", "",
             "## What changed", "", "Step 4 learned routes from TF-IDF text. This step keeps that text and adds yes/no flags: does this example contain a mined combination, or satisfy a learned rule's condition? Each classifier learns how much those flags matter.",
             "A rule flag is not a forced route. There is no first-match rule override or direct fallback here; the classifier still makes the decision. When no auxiliary condition matches, it can still use the text. Conditions shared between pattern/rule banks are merged to avoid counting the same signal twice.",
             "We also tested individual items and raw context/length cues. These controls check whether improvements come from adding extra raw information rather than mining combinations.", "",
             "## Comparison", "", "Macro F1 gives direct, internet and RAG equal importance; higher is better. Each cell is the best of the same six classifier settings for that feature choice.", "",
             "| Inputs | SVM | Logistic regression | Complement Naive Bayes |", "|---|---:|---:|---:|"]
    for variant in variant_order:
        lines.append("| " + NAMES[variant] + " | " + " | ".join(f"{all_models[variant][family]['validation']['macro_f1']:.4f}" for family in FAMILIES) + " |")
    lines += ["", f"For the strongest family, SVM + 1,000 patterns scores {selected['text-fim1000']['LinearSVC']['validation']['macro_f1']:.5f}, while text + simple context/length cues scores {selected['text-shape']['LinearSVC']['validation']['macro_f1']:.5f}. Their difference is only {selected['text-fim1000']['LinearSVC']['validation']['macro_f1'] - selected['text-shape']['LinearSVC']['validation']['macro_f1']:.6f}. This provides little evidence of an added practical benefit from mining over that simpler control in this experiment.",
              f"Rule conditions help Naive Bayes: macro F1 rises from {baseline['ComplementNB']['validation']['macro_f1']:.4f} to {selected['text-arm']['ComplementNB']['validation']['macro_f1']:.4f}. It still scores below the leading SVM. Mining's benefit is therefore specific to the classifier and feature recipe, rather than universal."]
    lines += ["", "## Strongest development result", "",
              f"The highest validation macro F1 is **{leader['model']['validation']['macro_f1']:.4f}**, accuracy **{leader['model']['validation']['accuracy']:.2%}**, from **{LABELS[leader_family]} / {NAMES[leader['variant']]}**. This is a development candidate, not the final project winner.",
              f"Against its own text-only family baseline, it makes {paired['newly_correct']} previously wrong validation examples correct and {paired['newly_wrong']} previously correct examples wrong. Reusing validation for many choices can favor the best observed score; no significance or independent-test gain is claimed.", "",
              "| Best input choice per family | Accuracy | Direct F1 | Internet F1 | RAG F1 |", "|---|---:|---:|---:|---:|"]
    for family in FAMILIES:
        result = best[family]["model"]["validation"]
        lines.append("| " + LABELS[family] + " / " + NAMES[best[family]["variant"]] + f" | {result['accuracy']:.2%} | " + " | ".join(f"{result['per_route'][route]['f1-score']:.4f}" for route in api["BASE"]["ROUTES"]) + " |")
    lines += ["", "## Do combinations add anything beyond individual items?", "",
              "Compare text + individual items + patterns with text + individual items. Both use exactly the same deduplicated raw-item columns. Positive changes below favor adding patterns; negative changes favor the raw-item control. Auxiliary normalization and regularization can also affect the comparison, so this is a controlled development comparison, not causal proof.", "",
              "| Classifier | Change with 1,000 patterns | Change with 5,000 patterns |", "|---|---:|---:|"]
    for family in FAMILIES:
        lines.append(f"| {LABELS[family]} | {changes[family]['1000']:+.4f} | {changes[family]['5000']:+.4f} |")
    lines += ["", "## Supplied-evidence checks", "", "The two control examples already contain the needed evidence, so their route should be direct. Correct counts for each family's best input choice:", "",
              "| Classifier | Input choice | Correct |", "|---|---|---:|"]
    for family in FAMILIES:
        variant = best[family]["variant"]
        subgroup = baseline_diagnostics[family]["validation"]["supplied_evidence_controls"] if variant == "text-only" else diagnostics[variant][family]["validation"]["supplied_evidence_controls"]
        correct = round(subgroup["accuracy"] * subgroup["rows"])
        lines.append(f"| {LABELS[family]} | {NAMES[variant]} | {correct}/{subgroup['rows']} |")
    lines += ["", "Two examples cannot establish general evidence-sufficiency performance. Source/template cues, model-derived labels and incomplete whole-report grouping remain limitations regardless of overall RAG F1. Direct/internet questions can also sit near the policy boundary between stable knowledge and a specific external-record lookup; disagreements need review against the recorded label reasons. No labels were changed to improve these scores.", "",
              "## How the added features were prepared", "",
              "- Patterns: 2-3-item combinations selected using training frequency and group counts only, without route labels or validation examples. We compared banks of 1,000 and 5,000. Logical redundancy and equal training coverage with a singleton/earlier pattern were removed.",
              "- Rules: the 2,251 conditions selected in Step 3, represented as binary flags. Their confidence and route labels are not feature values. This bank was already selected during development using validation; it is not independent evidence. It includes 160 single-item conditions, so an ARM gain can reflect label-informed feature selection as well as combinations.",
              "- Raw controls: context presence/word-count bins, and the full individual-item vocabulary. Equal training-coverage duplicates are collapsed consistently. The raw-item control contains lexical bigrams too; it tests multi-item conjunctions beyond the existing item recipe, not merely unigrams.",
              "- Combination: merge conditions first, then normalize the entire auxiliary block to unit L2 per example (all-zero stays zero). Append it with fixed weight1 to unchanged TF-IDF; no final normalization. All values stay sparse and nonnegative. See [sklearn normalization](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.normalize.html).",
              "- Training: nine feature choices x three classifiers x six settings = 162 new fits. Same frozen classifier grid, convergence and tie policies as Step 4; baseline models were reused. No weight/threshold search was added after observing scores.", "",
              f"The 5,000 frequency-ranked patterns cover at least {feature_audit['fim_selection']['minimum_selected_training_count']:,} training examples each. This strategy emphasizes common patterns and can miss rarer useful ones; its results do not rank every possible mining/feature-selection approach.",
              "Equal training coverage is a redundancy heuristic, not proof that two conditions behave identically on new wording. A pre-fit build found inconsistent duplicate handling between raw controls and unions; it was preserved as features-v1 and excluded. The corrected features-v2 was independently checked before any Step 5 model was fitted.", "",
              "## Verification and files", "", "Four focused feature tests passed, including conjunction matching, column unions and sparse scaling. Every saved auxiliary column was independently checked with sorted row-list intersections; all selected FIM supports/groups were recounted. All saved candidate predictions and confusion-derived metrics were checked using reloaded models and a separate calculation of normalized auxiliary scores. Checksums protect the frozen inputs/outputs. Convergence attempts and any failures remain in grid.json.",
              "Validation results have been selected and inspected repeatedly; the final sealed test is still required. No examples or labels were changed. Group/source/context metrics, error samples and the full grid are local files for review, not new independent evaluations.",
              "Feature banks: artifacts/ablations/features-v2. Models/predictions/diagnostics: artifacts/ablations/classifiers-v1. Checks: artifacts/ablations/checks-v1. This report folder contains comparison.csv, grid.csv, summary.json, selected-subgroups.json and errors.json. Exact commands are in docs/command-logs/step-5.md/.jsonl.",
              "The two authorized checkpoint commits are 69a566c and 74a7a9e; Step 5 source changes remain uncommitted. Nothing pushed, no packages installed and no test evaluation. Stop for review before the planned frozen-encoder benchmark.", ""]
    comparison = io.StringIO(newline="")
    writer = csv.writer(comparison, lineterminator="\n")
    writer.writerow(["variant", "family", "candidate", "auxiliary_columns", "accuracy", "macro_f1", "direct_f1", "internet_f1", "rag_f1", "group_weighted_macro_f1"])
    for variant in variant_order:
        for family in FAMILIES:
            row = all_models[variant][family]
            val = row["validation"]
            writer.writerow([variant, family, row["id"], row.get("auxiliary_columns", 0), val["accuracy"], val["macro_f1"],
                             *[val["per_route"][route]["f1-score"] for route in api["BASE"]["ROUTES"]], val["group_weighted_macro_f1"]])
    grid_csv = io.StringIO(newline="")
    writer = csv.writer(grid_csv, lineterminator="\n")
    writer.writerow(["candidate", "variant", "family", "status", "fit_seconds", "attempts", "train_macro_f1", "validation_macro_f1", "validation_accuracy"])
    for row in grid:
        writer.writerow([row["id"], row["variant"], row["family"], row["status"], sum(a["fit_seconds"] for a in row["attempts"]), len(row["attempts"]),
                         row.get("train", {}).get("macro_f1"), row.get("validation", {}).get("macro_f1"), row.get("validation", {}).get("accuracy")])
    summary = {"source_audit_sha256": api["sha"](folder / "audit.json"), "best_by_family": best, "leader_family": leader_family,
               "leader_variant": leader["variant"], "leader_validation": leader["model"]["validation"], "leader_vs_same_family_text": paired,
               "raw_item_control_fim_macro_f1_differences": changes, "leader_error_counts": dict(counts), "leader_controls": controls,
               "requested_candidates": audit["requested_candidates"], "completed_candidates": audit["completed_candidates"]}
    payloads = {"report.md": ("\n".join(lines)).encode("utf-8"), "comparison.csv": comparison.getvalue().encode("utf-8"), "grid.csv": grid_csv.getvalue().encode("utf-8")}
    for name, value in (("summary.json", summary), ("selected-subgroups.json", diagnostics), ("errors.json", errors)):
        payloads[name] = (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    output = project / "artifacts/ablations/reports/v1"
    output.mkdir(parents=True, exist_ok=True)
    for name, value in payloads.items():
        path = output / name
        if path.exists() and path.read_bytes() != value:
            raise ValueError("Existing report differs: " + name)
        path.write_bytes(value)
    manifest = {"source_audit_sha256": api["sha"](folder / "audit.json"), "reporter_sha256": api["sha"](Path(__file__)),
                "feature_audit_sha256": api["sha"](feature_folder / "audit.json"), "reference_sha256": references,
                "output_sha256": {name: api["sha"](output / name) for name in payloads}}
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing report manifest differs")
    api["save_json"](path, manifest)
    print(json.dumps({key: summary[key] for key in ("leader_family", "leader_variant", "leader_vs_same_family_text", "raw_item_control_fim_macro_f1_differences", "leader_controls")}, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    summarize()
