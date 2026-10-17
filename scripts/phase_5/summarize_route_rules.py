"""Local ARM development report; never evaluate the independent test set."""
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
import runpy

import numpy as np
from sklearn.metrics import f1_score

PROJECT = Path(__file__).resolve().parents[2]


def summarize(project=PROJECT):
    project = Path(project).resolve()
    api = runpy.run_path(str(project / "scripts/phase_5/build_route_rules.py"))
    source = project / "artifacts/arm/v1"
    audit = api["verify"](project)
    model = json.loads((source / "model.json").read_text(encoding="utf-8"))
    diagnostics = json.loads((source / "diagnostics.json").read_text(encoding="utf-8"))
    majority = json.loads((source / "majority-baseline.json").read_text(encoding="utf-8"))
    decoded = json.loads((source / "decoded-rules.json").read_text(encoding="utf-8"))
    grid = json.loads((source / "validation-grid.json").read_text(encoding="utf-8"))
    vocabulary = json.loads((project / "artifacts/features/v1/transaction_vocabulary.json").read_text(encoding="utf-8"))
    validation = api["load_split"](project, "validation", len(vocabulary))
    train = api["load_split"](project, "train", len(vocabulary))
    with (source / "validation.predictions.csv").open(encoding="utf-8", newline="") as handle:
        predictions = list(csv.DictReader(handle))
    labels = validation["labels"]
    predicted = np.array([model["routes"].index(row["predicted_route"]) for row in predictions])
    group_sizes = Counter(row["development_group_id"] for row in validation["metadata"])
    weights = [1 / group_sizes[row["development_group_id"]] for row in validation["metadata"]]
    group_weighted_macro = float(f1_score(labels, predicted, labels=[0, 1, 2], average="macro", sample_weight=weights, zero_division=0))
    errors, error_counts, controls = [], Counter(), []
    for index, (row, meta, prediction) in enumerate(zip(validation["rows"], validation["metadata"], predictions)):
        if row["route"] != prediction["predicted_route"]:
            kind = row["route"] + "->" + prediction["predicted_route"]
            error_counts[kind] += 1
            # Fixed deterministic sample per confusion type, never used to refit.
            if error_counts[kind] <= 5:
                errors.append({"row_index": index, "id": row["id"], "prompt": row["prompt"], "user_context": row["user_context"],
                               "label_reason": row["label_reason"], "source": meta["source_dataset"],
                               "true_route": row["route"], "predicted_route": prediction["predicted_route"],
                               "first_rule_index": int(prediction["first_rule_index"])})
        if meta.get("training_v1", {}).get("selection_reason") == "checked_supplied_evidence_counterpart":
            controls.append({"id": row["id"], "true_route": row["route"], "predicted_route": prediction["predicted_route"],
                             "first_rule_index": int(prediction["first_rule_index"]), "source": meta["source_dataset"]})
    for record, rule in zip(decoded, model["rules"]):
        mask = api["matches"](rule["items"], train["masks"])
        group_counts = Counter(train["metadata"][i]["development_group_id"] for i in api["positions"](mask))
        record["largest_training_group_fraction"] = max(group_counts.values()) / rule["antecedent_count"]
        record["antecedent_groups"] = len(group_counts)
    high_source = sum(r["largest_source_fraction"] >= .9 for r in decoded)
    group_dominated = sum(r["largest_training_group_fraction"] >= .5 for r in decoded)
    route_counts = Counter(r["route"] for r in decoded)
    unreliable = [r["index"] for r in decoded if r["validation_matches"] >= 10 and r["validation_confidence"] < .7]
    unmatched = sum(r["validation_matches"] == 0 for r in decoded)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["setting", "joint_count", "confidence", "lift", "correct_groups", "rules", "validation_macro_f1", "validation_accuracy", "rule_coverage", "fallback_rows", "conflicting_rows"])
    for result in grid:
        s, v = result["settings"], result["validation"]
        writer.writerow([result["id"], s["min_joint_count"], s["min_confidence"], s["min_lift"], s["min_correct_groups"], result["rules"],
                         v["macro_f1"], v["accuracy"], v["rule_coverage"], v["fallback_rows"], result["conflicting_validation_rows"]])
    best, performance = model["selected_setting"], diagnostics["validation"]["overall"]
    class_prior = np.bincount(train["labels"], minlength=3) / len(train["labels"])
    minimum_possible_lift = min(json.loads((source / "config.json").read_text(encoding="utf-8"))["min_confidences"]) / max(class_prior)
    counts = audit["candidate_counts"]
    lines = ["# Step 3 - class association rules", "", "Development results only. The independent test set remains sealed.", "",
             "## Result", "", f"Selected setting: `{best['id']}`. {len(decoded):,} ordered rules: " + ", ".join(f"{route} {route_counts[route]}" for route in model["routes"]) + ".",
             f"Validation macro F1 **{performance['macro_f1']:.4f}**, accuracy **{performance['accuracy']:.4f}**; majority baseline macro F1 {majority['validation']['macro_f1']:.4f}.",
             f"Rule coverage {performance['rule_coverage']:.2%}; {performance['fallback_rows']:,} rows use the training-majority default ({model['fallback_route']}). Matched-row accuracy {performance['matched_accuracy']:.2%}.",
             f"{diagnostics['validation']['conflicting_rows']:,} validation rows match rules for more than one route; first-match precedence resolves these. Coverage is not accuracy.",
             f"Equal-total-weight per development group gives validation macro F1 {group_weighted_macro:.4f}. This descriptive diagnostic is not an independent split or a selection score.", "",
             "| Route | Precision | Recall | F1 | Rows |", "|---|---:|---:|---:|---:|"]
    for route in model["routes"]:
        p = performance["per_route"][route]
        lines.append(f"| {route} | {p['precision']:.4f} | {p['recall']:.4f} | {p['f1-score']:.4f} | {int(p['support'])} |")
    lines += ["", "Confusion matrix: rows true and columns predicted, order direct/internet/rag.", "", "```text", *[str(row) for row in performance["confusion_matrix"]], "```", "",
              "## Method", "", "An antecedent contains 1-3 observed items; its consequent is exactly one route. The count-25 verified FIM pool is sufficient for every rule in the grid: joint support cannot exceed antecedent support. Higher cutoffs filter these counts; miners are not ensembled and labels are never input items.",
              "For N training examples: antecedent count = count(X); joint rule count = count(X AND route); support = joint/N; confidence = joint/count(X); lift = confidence/(training route count/N). The four ARM support cutoffs refer to JOINT counts, unlike the antecedent-only FIM cutoffs. No validation rows contribute these statistics.",
              "Following the class-rule formulation and first-match covering idea in [Liu, Hsu and Ma (1998)](https://cdn.aaai.org/KDD/1998/KDD98-012.pdf), this implementation is a bounded CBA-inspired variant, not full CBA. It uses a fixed global-majority fallback, exact subset-confidence pruning, and group floors, without CBA's pessimistic-error or best-prefix pruning. [SPMF](https://www.philippe-fournier-viger.com/spmf/AssociationRulesWithLift.php) documents the association measures.",
              "The pre-validation grid has 48 settings: joint count 25/50/100/250, confidence .7/.8/.9, lift 1.1/1.25, and at least 5/20 distinct groups among correctly labelled training matches. Choose validation macro F1; exact ties prefer fewer rules then stricter thresholds. These are engineering choices, not statistically calibrated reliability guarantees.",
              f"Both lift cutoffs are nonbinding: confidence >=.7 and the largest training class prior {max(class_prior):.4f} imply lift >={minimum_possible_lift:.4f}. Thus the 48 declared combinations contain at most 24 effective settings before further duplication; choosing 1.25 by tie-break is not evidence of a lift benefit. The grid was not expanded after validation results were seen.",
              "Prune logically implied conditions and any antecedent whose nonempty proper subset has at least equal same-route training confidence. Rank by confidence, joint count, shorter antecedent, item IDs and route. Remove identical training coverage; retain only rules covering a newly correct training row and remove all newly covered rows. These simplifying heuristics can change unseen coverage and are not claimed optimal.", "",
              "## Pruning and inspection", "", "```json", json.dumps(counts, indent=2), "```", "",
              f"Of {len(decoded)} selected rules, {high_source} have >=90% of training matches from one source; {group_dominated} have >=50% from one development group. Group floors reduce repetition effects but do not guarantee source-independent signals.",
              f"{unmatched} rules have no validation matches. {len(unreliable)} rules have >=10 validation matches and confidence below .7 (diagnostic only; no individual rule was removed using validation). See `rule-review.json`.", "",
              "Selected examples below are the highest-ranked rule for each route, with training statistics; they illustrate learned cues and do not prove policy sufficiency.", ""]
    for route in model["routes"]:
        record = next((r for r in decoded if r["route"] == route), None)
        if record:
            lines.append(f"- {route}: `{' AND '.join(record['antecedent'])}`; joint {record['joint']}, confidence {record['confidence']:.3f}, lift {record['lift']:.3f}, correct groups {record['correct_groups']}.")
    lines += ["", "Inspection: the leading RAG rule combines a short context with the word 'answer'; it does not establish that a separate document is required. The leading direct rule combines context length and common words, rather than detecting sufficient evidence. These are source/style proxies. The price+stock internet example has a plausible lookup interpretation, but the antecedent alone does not guarantee the policy route. This interpretation is based on the decoded conditions and their training source distribution; high validation scores do not establish semantic understanding."]
    lines += ["", "## Validation diagnostics and limitations", "", "| Subgroup | Rows | Macro F1 | Accuracy | Rule coverage |", "|---|---:|---:|---:|---:|"]
    for name, result in diagnostics["validation"]["subgroups"].items():
        lines.append(f"| {name} | {result['rows']} | {result['macro_f1']:.4f} | {result['accuracy']:.4f} | {result['rule_coverage']:.3f} |")
    lines += ["", "Subgroup macro F1 always uses all three routes; scores for groups missing a route are not directly comparable to the overall score. Per-route metrics and accuracy are in diagnostics.json.", "",
              f"Supplied-evidence controls: {sum(r['true_route'] == r['predicted_route'] for r in controls)}/{len(controls)} correct in validation. This tiny subgroup cannot establish evidence-sufficiency generalization.", "",
              "Removing all rules touching a field from the already selected model (fixed order/fallback; no retraining or reselection):", "", "| Removed rules | Remaining rules | Macro F1 | Coverage |", "|---|---:|---:|---:|"]
    for name, result in diagnostics["validation"]["fixed_model_rule_removal_diagnostics"].items():
        lines.append(f"| {name} | {result['rules']} | {result['macro_f1']:.4f} | {result['rule_coverage']:.3f} |")
    lines += ["", "These removals probe dependence on fields, not causal importance or independently trained ablations. Regular document-reference wording, dataset topics, missing full-report IDs and the small control pool remain limitations. High confidence in source-specific language can be a shortcut. Labels remain model/policy-derived. No changes were made to frozen examples or labels.",
              "Validation selected 1 of 48 settings and was inspected for errors, so these are development estimates and may be optimistic. No new search was added after seeing these scores. errors.json contains a fixed sample of up to five errors per confusion type for review; it is not an independent evaluation.", "",
              "## Verification and files", "", "Seven focused unit checks passed before fitting. verify_route_rules.py independently recounts every selected rule horizontally, replays every saved prediction horizontally, checks each sparse indicator column, and samples 64 pre-cover candidates. checks-v1/verification.json records the result. Input/output checksums protect frozen upstream data and outputs.",
              "The local model, candidate bank, decoded rules, 48-setting grid, source/context diagnostics, majority baseline, aligned train/validation predictions and binary CSR rule indicators are in artifacts/arm/v1. Indicator columns follow model.json rule order; metadata/IDs/labels are excluded. These files support later classifier ablations; no conventional classifiers were fitted here.",
              "Exact commands and failures are in docs/command-logs/step-3.md, with bootstrap exceptions in step-3-bootstrap.md. No packages installed, no commit/push and no test evaluation. Stop for review before Step 4 text baselines.", ""]
    out = project / "artifacts/arm/reports/v1"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"source_audit_sha256": api["sha"](source / "audit.json"), "selected_setting": best["id"], "rules": len(decoded),
               "validation": performance, "majority_validation_macro_f1": majority["validation"]["macro_f1"],
               "group_weighted_validation_macro_f1": group_weighted_macro, "high_source_concentration_rules": high_source,
               "group_dominated_rules": group_dominated, "supplied_evidence_controls": controls, "validation_error_counts": dict(error_counts),
               "validation_unreliable_rule_indices": unreliable}
    summary["minimum_lift_implied_by_confidence_and_priors"] = float(minimum_possible_lift)
    summary["lift_grid_nonbinding"] = True
    payloads = {"report.md": ("\n".join(lines)).encode("utf-8"), "validation-grid.csv": buffer.getvalue().encode("utf-8")}
    for name, value in (("summary.json", summary), ("rule-review.json", decoded), ("errors.json", errors)):
        payloads[name] = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    for name, value in payloads.items():
        path = out / name
        if path.exists() and path.read_bytes() != value:
            raise ValueError("Frozen report differs: " + name)
        path.write_bytes(value)
    manifest = {"source_audit_sha256": api["sha"](source / "audit.json"), "reporter_sha256": api["sha"](Path(__file__)),
                "output_sha256": {name: api["sha"](out / name) for name in payloads}}
    path = out / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing report manifest differs")
    api["save_json"](path, manifest)
    print(json.dumps({key: value for key, value in summary.items() if key != "validation"}, indent=2))
    return summary


if __name__ == "__main__":
    summarize()
