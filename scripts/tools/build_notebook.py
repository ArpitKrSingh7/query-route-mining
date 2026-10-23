"""Build the preparation notebook from the maintained workflow scripts."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
cells = []


def add(kind, source):
    cell = {"cell_type": kind, "id": f"cell-{len(cells):02d}", "metadata": {},
            "source": source.strip().splitlines(keepends=True)}
    if cell["source"]:
        cell["source"][-1] = cell["source"][-1].rstrip("\n")
    if kind == "code":
        cell.update({"execution_count": None, "outputs": []})
    cells.append(cell)


add("markdown", """
# Data preparation

Prepare Dolly-15k and FreshQA, then inspect and align four additional sources separately.
""")
add("markdown", """
## Setup

Select the project `.venv` kernel. See the README for installation commands.
""")
add("code", r"""
from pathlib import Path
import sys
import json
import csv
import hashlib
from datetime import datetime, timezone, timedelta

PROJECT_ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
                     if (p / "README.md").is_file() and (p / "pyproject.toml").is_file()), None)
if PROJECT_ROOT is None:
    raise RuntimeError("Open the notebook inside a copy of this project.")
if Path(sys.prefix).resolve() != (PROJECT_ROOT / ".venv").resolve():
    raise RuntimeError("Select this project's .venv kernel before running data operations.")
RUN_DATE = datetime.now(timezone(timedelta(hours=5.5))).date().isoformat()
print("Project venv verified:", PROJECT_ROOT.name)
print("Python version:", sys.version.split()[0])
print("Audit date (IST):", RUN_DATE)
""")
add("markdown", """
## Download

Fetch the original datasets; keep existing downloads.
""")
download_source = (ROOT / "scripts" / "phase_1" / "download_data.py").read_text(encoding="utf-8")
download_source = download_source.replace("PROJECT = Path(__file__).resolve().parents[2]", "PROJECT = PROJECT_ROOT")
download_source = download_source.split('\nif __name__ == "__main__":', 1)[0]
add("code", download_source + "\n\ndownload()\nRAW_DIR = PROJECT / 'data' / 'raw'\n")
add("markdown", """
## Inspect

Check record counts, columns, and source categories.
""")
add("code", r"""
from collections import Counter

dolly_raw = [json.loads(line) for line in (RAW_DIR / "databricks-dolly-15k.jsonl")
             .read_text(encoding="utf-8-sig").splitlines() if line.strip()]
with (RAW_DIR / "freshqa_2026-04-21.csv").open(encoding="utf-8-sig", newline="") as handle:
    fresh_raw_rows = list(csv.reader(handle))
fresh_header_index = next(i for i, row in enumerate(fresh_raw_rows) if "question" in row and "id" in row)
fresh_header = fresh_raw_rows[fresh_header_index]
fresh_raw = [dict(zip(fresh_header, row)) for row in fresh_raw_rows[fresh_header_index + 1:]
             if any(value.strip() for value in row)]
print("Dolly rows:", len(dolly_raw))
print("Dolly columns:", list(dolly_raw[0]))
print("Dolly categories:", dict(Counter(row["category"] for row in dolly_raw)))
print("FreshQA rows:", len(fresh_raw))
print("FreshQA header starts at CSV record:", fresh_header_index + 1)
print("FreshQA columns:", fresh_header)
print("FreshQA fact types:", dict(Counter(row["fact_type"] for row in fresh_raw)))
""")
add("markdown", """
## Clean

Normalize Unicode and line endings, remove fully identical records, and flag review cases.
""")
clean_source = (ROOT / "scripts" / "phase_1" / "clean_datasets.py").read_text(encoding="utf-8")
clean_source = clean_source.replace("PROJECT = Path(__file__).resolve().parents[2]", "PROJECT = PROJECT_ROOT")
prefix, remaining = clean_source.split("def clean(", 1)
clean_function, remaining = ("def clean(" + remaining).split("def csv_text(", 1)
helpers, run_source = ("def csv_text(" + remaining).split("def run():", 1)
run_source = ("def run():" + run_source).split('\nif __name__ == "__main__":', 1)[0]
run_start = run_source.index('    raw = PROJECT / "data" / "raw"')
run_source = "def clean_sources(record_date=None):\n    args = argparse.Namespace(record_date=record_date)\n" + run_source[run_start:]
add("code", prefix)
add("code", clean_function)
add("code", helpers + "\n\n" + run_source)
add("code", r"""
# Hand-checkable checks for the important cleaning decisions.
assert normalize("line one\r\n    code\rline three") == "line one\n    code\nline three"
assert normalize("e\u0301") == "\u00e9"
assert normalize(" \t\n") == ""
sample = {"instruction": "Explain this example", "context": "", "response": "First answer", "category": "general_qa"}
alternative = {**sample, "response": "Another answer"}
empty = {**sample, "instruction": "  "}
kept, _, _, check_audit = clean([(1, sample, None), (2, dict(sample), None),
                                (3, alternative, None), (4, empty, None)],
                               DOLLY_FIELDS, "instruction", ["instruction", "context"], ["category"], "dolly")
assert len(kept) == 2 and kept[1]["response"] == "Another answer"
assert check_audit["identical_records_removed"] == 1
assert check_audit["empty_requests_excluded"] == 1
assert kept[0]["context"] == ""
quoted = [{"a": 'a comma, then a quote "', "b": "line one\nline two"}]
assert list(csv.DictReader(io.StringIO(csv_text(quoted, ["a", "b"]), newline=""))) == quoted
print("Cleaning checks passed.")
""")
add("code", r"""
CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"
expected_cleaned = ["databricks-dolly-15k.cleaned.jsonl", "freshqa_2026-04-21.cleaned.csv",
                    "dolly.provenance.csv", "dolly.review.csv", "freshqa.provenance.csv",
                    "freshqa.review.csv", "cleaning_audit.json"]
present = [(CLEANED_DIR / filename).exists() for filename in expected_cleaned]
if any(present) and not all(present):
    raise RuntimeError("Partial cleaned output exists. Inspect it before continuing; nothing was overwritten.")
if all(present):
    print("Kept existing cleaned datasets and audit.")
else:
    clean_sources(record_date=RUN_DATE)
cleaning_audit = json.loads((CLEANED_DIR / "cleaning_audit.json").read_text(encoding="utf-8"))
for name, info in cleaning_audit["datasets"].items():
    assert hashlib.sha256((PROJECT_ROOT / info["raw_file"]).read_bytes()).hexdigest() == info["raw_sha256"]
    assert hashlib.sha256((PROJECT_ROOT / info["cleaned_file"]).read_bytes()).hexdigest() == info["cleaned_sha256"]
    print(name, ":", info["input_records"], "->", info["output_records"], "records")
""")
add("markdown", """
## Align columns

Both tables use `id`, `prompt`, `user_context`, `route`, and `label_reason`.
Answers and source metadata stay in companion files. Annotation fields start blank.
""")
prep_source = (ROOT / "scripts" / "phase_1" / "prepare_columns.py").read_text(encoding="utf-8")
prep_source = prep_source.replace("PROJECT = Path(__file__).resolve().parents[2]", "PROJECT = PROJECT_ROOT")
prep_prefix, prep_run = prep_source.split("def main():", 1)
prep_run = ("def main():" + prep_run).split('\nif __name__ == "__main__":', 1)[0]
prep_start = prep_run.index('    cleaned = PROJECT / "data" / "cleaned"')
prep_run = "def prepare_separate_tables(record_date=None):\n    args = argparse.Namespace(record_date=record_date)\n" + prep_run[prep_start:]
add("code", prep_prefix)
add("code", prep_run)
add("code", r"""
PREPARED_DIR = PROJECT_ROOT / "data" / "prepared"
expected_prepared = ["dolly.annotation.csv", "dolly.metadata.jsonl", "freshqa.annotation.csv",
                     "freshqa.metadata.jsonl", "column_preparation_audit.json"]
present = [(PREPARED_DIR / filename).exists() for filename in expected_prepared]
if any(present) and not all(present):
    raise RuntimeError("Partial prepared output exists. Inspect it first; nothing was overwritten.")
if all(present):
    print("Kept existing annotation files: possible human labels will not be overwritten.")
else:
    prepare_separate_tables(record_date=RUN_DATE)
""")
add("markdown", """
## Validate

Check row counts, text preservation, IDs, metadata joins, and allowed route values.
""")
add("code", r"""
with (CLEANED_DIR / "freshqa_2026-04-21.cleaned.csv").open(encoding="utf-8", newline="") as handle:
    cleaned_fresh = list(csv.DictReader(handle))
cleaned_sources = {
    "dolly": [json.loads(line) for line in (CLEANED_DIR / "databricks-dolly-15k.cleaned.jsonl")
              .read_text(encoding="utf-8").splitlines()],
    "freshqa": cleaned_fresh,
}
all_prepared_ids = set()
for name, original in cleaned_sources.items():
    with (PREPARED_DIR / f"{name}.annotation.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == FIELDS
        prepared = list(reader)
    metadata = [json.loads(line) for line in (PREPARED_DIR / f"{name}.metadata.jsonl")
                .read_text(encoding="utf-8").splitlines()]
    assert len(prepared) == len(original) == len(metadata)
    identifiers = [row["id"] for row in prepared]
    assert len(set(identifiers)) == len(identifiers)
    assert not all_prepared_ids.intersection(identifiers)
    all_prepared_ids.update(identifiers)
    assert identifiers == [row["id"] for row in metadata]
    for old, new in zip(original, prepared, strict=True):
        assert new["prompt"] == old["instruction" if name == "dolly" else "question"]
        assert new["user_context"] == (old["context"] if name == "dolly" else "")
        assert new["route"] in {"", "rag", "internet", "direct"}
    print(name, ":", len(prepared), "rows;", sum(bool(row["route"]) for row in prepared), "route labels assigned")
    for row in prepared[:2]:
        print({"id": row["id"], "prompt_preview": row["prompt"][:100], "route": row["route"]})
print("Prepared tables validated.")
""")
add("markdown", """
## Integrate

Combine the prepared tables. Preserve labels and metadata; flag repeated inputs for review.
""")
integration_source = (ROOT / "scripts" / "phase_2" / "integrate_datasets.py").read_text(encoding="utf-8")
integration_source = integration_source.replace("PROJECT = Path(__file__).resolve().parents[2]", "PROJECT = PROJECT_ROOT")
integration_source = integration_source.split('\nif __name__ == "__main__":', 1)[0]
integration_helpers, integration_run = integration_source.split("def integrate(record_date=None):", 1)
add("code", integration_helpers)
add("code", "def integrate(record_date=None):" + integration_run)
add("code", r"""
INTEGRATED_DIR = PROJECT_ROOT / "data" / "integrated"
expected_integrated = ["queries.csv", "metadata.jsonl", "review.csv", "integration_audit.json"]
present = [(INTEGRATED_DIR / name).exists() for name in expected_integrated]
if any(present) and not all(present):
    raise RuntimeError("Partial integrated output exists; inspect it before continuing.")
if all(present):
    print("Kept existing integrated files and annotations.")
else:
    integrate(record_date=RUN_DATE)
integration_audit = json.loads((INTEGRATED_DIR / "integration_audit.json").read_text(encoding="utf-8"))
for relative_path, checksum in integration_audit["input_sha256"].items():
    assert hashlib.sha256((PROJECT_ROOT / relative_path).read_bytes()).hexdigest() == checksum, "Prepared inputs changed; review the integration."
with (INTEGRATED_DIR / "queries.csv").open(encoding="utf-8", newline="") as handle:
    reader = csv.DictReader(handle)
    assert reader.fieldnames == FIELDS
    integrated_rows = list(reader)
integrated_metadata = [json.loads(line) for line in (INTEGRATED_DIR / "metadata.jsonl")
                       .read_text(encoding="utf-8").splitlines()]
input_rows = [row for name in ("dolly", "freshqa") for row in read_source(PREPARED_DIR, name)["rows"]]
assert len(integrated_rows) == len(input_rows) == len(integrated_metadata)
assert [row["id"] for row in integrated_rows] == [record["id"] for record in integrated_metadata]
assert len({row["id"] for row in integrated_rows}) == len(integrated_rows)
for original, merged, meta in zip(input_rows, integrated_rows, integrated_metadata, strict=True):
    assert all(original[field] == merged[field] for field in ("id", "prompt", "user_context"))
    assert merged["route"] in ROUTES
    assert meta["input_group_id"] == group_key(merged)
print("Integrated records:", len(integrated_rows))
print("Assigned routes:", sum(bool(row["route"]) for row in integrated_rows))
print("Repeated input groups:", integration_audit["repeated_input_groups"])
print("Cross-source groups:", integration_audit["cross_source_repeated_input_groups"])
""")
add("markdown", """
## Review route policy

Inspect 45 existing examples and proposed decisions. This cell does not change labels.
The local synthetic dataset is required for this review.
""")
add("code", r"""
import runpy

policy_review = runpy.run_path(str(PROJECT_ROOT / "scripts" / "phase_3" / "review_policy.py"))
if (PROJECT_ROOT / "data" / "synthetic" / "queries.csv").exists():
    review_records = policy_review["review_examples"](PROJECT_ROOT)
    print(json.dumps(policy_review["summary"](review_records), indent=2))
    # Inspect review_records[index] for the complete prompt and supplied context.
else:
    review_records = []
    print("Policy review skipped: local synthetic examples are not present.")
""")
add("markdown", """
## Review existing labels

Replay recorded semantic decisions. Existing inputs and later annotation edits are checked first.
""")
add("code", r"""
label_review = runpy.run_path(str(PROJECT_ROOT / "scripts" / "phase_3" / "review_labels.py"))
if (PROJECT_ROOT / "data" / "synthetic" / "queries.csv").exists():
    reviewed_sources, recorded_reviews, pending_application = label_review["prepare"](PROJECT_ROOT)
    label_review["apply_reviews"](reviewed_sources, PROJECT_ROOT)
    review_audit = label_review["audit"](reviewed_sources, recorded_reviews, pending_application)
    print("Recorded semantic reviews:", review_audit["recorded_reviews"])
    for name, stats in review_audit["sources"].items():
        print(name, stats["route_counts"], "| excluded:", stats["excluded"],
              "| remaining semantic review:", stats["remaining_semantic_review"])
else:
    print("Label review skipped: local synthetic examples are not present.")
""")
add("markdown", """
## Download additional sources

Keep QASPER, TAT-QA, CRAG and FRAMES raw files. CRAG's compressed download is about 739 MB.
""")
additional_download = (ROOT / "scripts/phase_1/download_additional_sources.py").read_text(encoding="utf-8")
additional_download = additional_download.replace("PROJECT = Path(__file__).resolve().parents[2]", "PROJECT = PROJECT_ROOT")
additional_download = additional_download.split('\nif __name__ == "__main__":', 1)[0]
add("code", additional_download + "\n\nadditional_manifest = download(PROJECT_ROOT)\n")
add("markdown", """
## Prepare separate sources

Clean and align the four sources separately. Evidence stays in raw files; annotation follows below.
""")
additional_preparation = (ROOT / "scripts/phase_1/prepare_additional_sources.py").read_text(encoding="utf-8")
additional_preparation = additional_preparation.replace("PROJECT = Path(__file__).resolve().parents[2]", "PROJECT = PROJECT_ROOT")
additional_preparation = additional_preparation.split('\nif __name__ == "__main__":', 1)[0]
add("code", additional_preparation)
add("code", """
additional_audit = run(PROJECT_ROOT)
for name, stats in additional_audit["datasets"].items():
    print(name, stats["input_records"], "->", stats["output_records"], "separate candidates")
""")
add("markdown", """
## Annotate additional sources

Apply document-reference adaptations and recorded public-query reviews. Keep sources separate.
""")
add("code", """
additional_routing = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_3/annotate_additional_sources.py"))
additional_composition = additional_routing["run"](PROJECT_ROOT, apply=True)
""")
add("markdown", """
## Select training dataset v1

Select whole TAT-QA excerpt groups and retain the other eligible sources. Keep checked evidence pairs together.
""")
add("code", """
training_selection = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_3/select_training_v1.py"))
training_v1_audit = training_selection["build"](PROJECT_ROOT)
""")
add("markdown", """
## Separate training and validation

Keep related documents, families and repeated questions together. Reserve about 15% for validation.
""")
add("code", """
development_split = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_4/split_training_v1.py"))
development_v1_audit = development_split["build"](PROJECT_ROOT)
""")
add("markdown", """
## Prepare features

Fit transaction vocabulary and word/character TF-IDF on training. Transform validation without fitting.
Requires the project's feature dependencies; artifacts stay local. No mining or classifiers run here.
""")
add("code", """
feature_preparation = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_4/prepare_features.py"))
feature_v1_audit = feature_preparation["build"](PROJECT_ROOT)
""")
add("markdown", """
## Compare frequent itemset miners

Use the approved local SPMF setup from the README. Compare training patterns and resources only.
Existing frozen results are verified and reused; rules and classifiers are separate steps.
""")
add("code", """
mining_results = PROJECT_ROOT / "artifacts/mining/v4"
if (mining_results / "audit.json").exists():
    mining_v1_audit = json.loads((mining_results / "audit.json").read_text(encoding="utf-8"))
    for relative, expected in mining_v1_audit["input_sha256"].items():
        with (PROJECT_ROOT / relative).open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == expected, relative
    for relative, expected in mining_v1_audit["output_sha256"].items():
        with (mining_results / relative).open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == expected, relative
    print("Verified existing mining comparison; no miners rerun.")
    print("All requested runs successful:", mining_v1_audit["all_requested_runs_complete"])
    print(json.dumps(mining_v1_audit["summary"], indent=2))
else:
    mining_comparison = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_5/benchmark_miners.py"))
    mining_v1_audit = mining_comparison["build"](PROJECT_ROOT)
""")
add("markdown", """
## Verify and summarize mining

Check matching pattern pools and support counts. Resource-limited outputs are excluded.
Reuse checksummed verification/report files; no rules or classifiers are trained.
""")
add("code", """
verification_dir = PROJECT_ROOT / "artifacts/mining/checks-v4"
if (verification_dir / "verification.json").exists():
    mining_verification = json.loads((verification_dir / "verification.json").read_text(encoding="utf-8"))
    assert mining_verification["source_audit_sha256"] == hashlib.sha256((mining_results / "audit.json").read_bytes()).hexdigest()
    for relative, expected in mining_verification["output_sha256"].items():
        with (verification_dir / relative).open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == expected, relative
else:
    mining_verifier = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_5/verify_mining_results.py"))
    mining_verification = mining_verifier["verify"](PROJECT_ROOT)
report_dir = PROJECT_ROOT / "artifacts/mining/reports/v4"
if (report_dir / "manifest.json").exists():
    report_manifest = json.loads((report_dir / "manifest.json").read_text(encoding="utf-8"))
    assert report_manifest["source_audit_sha256"] == mining_verification["source_audit_sha256"]
    for relative, expected in report_manifest["output_sha256"].items():
        with (report_dir / relative).open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == expected, relative
    mining_summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
else:
    mining_reporter = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_5/summarize_benchmark.py"))
    mining_summary = mining_reporter["summarize"](PROJECT_ROOT)
print("Recommended mining default:", mining_summary["recommended_default"])
""")
add("markdown", """
## Route rules

Build training-only class association rules and choose thresholds using validation.
The ARM-only baseline uses ordered matching rules and a training-majority fallback.
The independent test set stays sealed.
""")
add("code", """
arm_api = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_5/build_route_rules.py"))
arm_dir = PROJECT_ROOT / "artifacts/arm/v1"
arm_audit = arm_api["verify"](PROJECT_ROOT) if (arm_dir / "audit.json").exists() else arm_api["build"](PROJECT_ROOT)
arm_model = json.loads((arm_dir / "model.json").read_text(encoding="utf-8"))
print("Selected ARM setting:", arm_audit["selected_setting_id"])
print("Rules:", arm_audit["rules"])
print("Validation macro F1:", arm_model["selected_setting"]["validation"]["macro_f1"])
""")
add("markdown", """
Check rule counts, predictions and feature alignment; inspect validation errors and source dependence.
These are development estimates. Classifier fitting follows separately.
""")
add("code", """
arm_checks = PROJECT_ROOT / "artifacts/arm/checks-v1/verification.json"
if arm_checks.exists():
    arm_verification = json.loads(arm_checks.read_text(encoding="utf-8"))
    assert arm_verification["source_audit_sha256"] == arm_api["sha"](arm_dir / "audit.json")
    assert arm_verification["verifier_sha256"] == arm_api["sha"](PROJECT_ROOT / "scripts/phase_5/verify_route_rules.py")
else:
    arm_verifier = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_5/verify_route_rules.py"))
    arm_verification = arm_verifier["verify"](PROJECT_ROOT)
arm_report_dir = PROJECT_ROOT / "artifacts/arm/reports/v1"
if (arm_report_dir / "manifest.json").exists():
    arm_report_manifest = json.loads((arm_report_dir / "manifest.json").read_text(encoding="utf-8"))
    assert arm_report_manifest["source_audit_sha256"] == arm_api["sha"](arm_dir / "audit.json")
    assert arm_report_manifest["reporter_sha256"] == arm_api["sha"](PROJECT_ROOT / "scripts/phase_5/summarize_route_rules.py")
    for relative, expected in arm_report_manifest["output_sha256"].items():
        assert arm_api["sha"](arm_report_dir / relative) == expected, relative
    arm_summary = json.loads((arm_report_dir / "summary.json").read_text(encoding="utf-8"))
else:
    arm_reporter = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_5/summarize_route_rules.py"))
    arm_summary = arm_reporter["summarize"](PROJECT_ROOT)
print("Validation rule coverage:", arm_summary["validation"]["rule_coverage"])
""")
add("markdown", """
## Text classifier baselines

Compare LinearSVC, L2 logistic regression and ComplementNB using the same frozen TF-IDF features.
Fit on training only; validation selects settings. Mined-feature ablations and final testing follow later.
""")
add("code", """
text_api = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_5/train_text_baselines.py"))
text_dir = PROJECT_ROOT / "artifacts/classifiers/text-v1"
text_audit = text_api["verify"](PROJECT_ROOT) if (text_dir / "audit.json").exists() else text_api["build"](PROJECT_ROOT)
text_selected = json.loads((text_dir / "selected.json").read_text(encoding="utf-8"))
for family, result in text_selected.items():
    print(family, result["parameters"], "validation macro F1:", result["validation"]["macro_f1"])
""")
add("markdown", """
Verify saved predictions and read the comparison, including source/context and supplied-evidence checks.
Validation scores are development estimates; the independent test set remains sealed.
""")
add("code", """
text_checks = PROJECT_ROOT / "artifacts/classifiers/checks-text-v1/verification.json"
if text_checks.exists():
    text_verification = json.loads(text_checks.read_text(encoding="utf-8"))
    assert text_verification["source_audit_sha256"] == text_api["sha"](text_dir / "audit.json")
    assert text_verification["verifier_sha256"] == text_api["sha"](PROJECT_ROOT / "scripts/phase_5/verify_text_baselines.py")
else:
    text_verifier = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_5/verify_text_baselines.py"))
    text_verification = text_verifier["verify"](PROJECT_ROOT)
text_report_dir = PROJECT_ROOT / "artifacts/classifiers/reports/text-v1"
if (text_report_dir / "manifest.json").exists():
    text_report_manifest = json.loads((text_report_dir / "manifest.json").read_text(encoding="utf-8"))
    assert text_report_manifest["source_audit_sha256"] == text_api["sha"](text_dir / "audit.json")
    assert text_report_manifest["reporter_sha256"] == text_api["sha"](PROJECT_ROOT / "scripts/phase_5/summarize_text_baselines.py")
    for relative, expected in text_report_manifest["reference_sha256"].items():
        assert text_api["sha"](PROJECT_ROOT / relative) == expected, relative
    for relative, expected in text_report_manifest["output_sha256"].items():
        assert text_api["sha"](text_report_dir / relative) == expected, relative
    text_summary = json.loads((text_report_dir / "summary.json").read_text(encoding="utf-8"))
else:
    text_reporter = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_5/summarize_text_baselines.py"))
    text_summary = text_reporter["summarize"](PROJECT_ROOT)
print("Leading text baseline on validation:", text_summary["leading_text_family"])
print("Supplied-evidence checks:", text_summary["control_counts"])
""")
add("markdown", """
## Mined-feature comparisons

Prepare pattern/rule conditions and raw-feature controls using training only.
The existing rule bank was selected in the earlier development step.
""")
add("code", """
mined_feature_api = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_5/prepare_mined_features.py"))
ablation_config = json.loads((PROJECT_ROOT / "scripts/phase_5/ablation_config.json").read_text(encoding="utf-8"))
mined_feature_dir = PROJECT_ROOT / ablation_config["feature_artifact"]
mined_feature_audit = mined_feature_api["verify"](PROJECT_ROOT) if (mined_feature_dir / "audit.json").exists() else mined_feature_api["build"](PROJECT_ROOT)
print({variant: info["columns"] for variant, info in mined_feature_audit["variants"].items()})
""")
add("markdown", """
Check every auxiliary column and the shared raw-item control before classifier fitting.
""")
add("code", """
mined_feature_checks_path = PROJECT_ROOT / "artifacts/ablations/checks-v1/features.json"
if mined_feature_checks_path.exists():
    mined_feature_checks = json.loads(mined_feature_checks_path.read_text(encoding="utf-8"))
    assert mined_feature_checks["source_audit_sha256"] == mined_feature_api["sha"](mined_feature_dir / "audit.json")
    assert mined_feature_checks["verifier_sha256"] == mined_feature_api["sha"](PROJECT_ROOT / "scripts/phase_5/verify_mined_features.py")
else:
    mined_feature_verifier = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_5/verify_mined_features.py"))
    mined_feature_checks = mined_feature_verifier["verify"](PROJECT_ROOT)
print("Auxiliary columns independently checked:", mined_feature_checks["all_binary_columns_independently_checked"])
""")
add("markdown", """
Compare the same classifier grid with patterns, rule conditions, both and raw controls.
Reuse the text-only baseline. Validation selects settings; the test set stays sealed.
""")
add("code", """
ablation_api = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_5/train_mined_ablations.py"))
ablation_dir = PROJECT_ROOT / "artifacts/ablations/classifiers-v1"
ablation_audit = ablation_api["verify"](PROJECT_ROOT) if (ablation_dir / "audit.json").exists() else ablation_api["build"](PROJECT_ROOT)
print("Completed ablation candidates:", ablation_audit["completed_candidates"], "/", ablation_audit["requested_candidates"])
""")
add("markdown", """
Verify saved predictions and normalization, then compare gains against the raw controls.
The semantic encoder benchmark follows separately.
""")
add("code", """
ablation_checks_path = PROJECT_ROOT / "artifacts/ablations/checks-v1/classifiers.json"
if ablation_checks_path.exists():
    ablation_checks = json.loads(ablation_checks_path.read_text(encoding="utf-8"))
    assert ablation_checks["source_audit_sha256"] == ablation_api["sha"](ablation_dir / "audit.json")
    assert ablation_checks["verifier_sha256"] == ablation_api["sha"](PROJECT_ROOT / "scripts/phase_5/verify_mined_ablations.py")
else:
    ablation_verifier = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_5/verify_mined_ablations.py"))
    ablation_checks = ablation_verifier["verify"](PROJECT_ROOT)
ablation_report_dir = PROJECT_ROOT / "artifacts/ablations/reports/v1"
if (ablation_report_dir / "manifest.json").exists():
    ablation_manifest = json.loads((ablation_report_dir / "manifest.json").read_text(encoding="utf-8"))
    assert ablation_manifest["source_audit_sha256"] == ablation_api["sha"](ablation_dir / "audit.json")
    assert ablation_manifest["feature_audit_sha256"] == ablation_api["sha"](mined_feature_dir / "audit.json")
    assert ablation_manifest["reporter_sha256"] == ablation_api["sha"](PROJECT_ROOT / "scripts/phase_5/summarize_mined_ablations.py")
    for relative, expected in ablation_manifest["reference_sha256"].items():
        assert ablation_api["sha"](PROJECT_ROOT / relative) == expected, relative
    for relative, expected in ablation_manifest["output_sha256"].items():
        assert ablation_api["sha"](ablation_report_dir / relative) == expected, relative
    ablation_summary = json.loads((ablation_report_dir / "summary.json").read_text(encoding="utf-8"))
else:
    ablation_reporter = runpy.run_path(str(PROJECT_ROOT / "scripts/phase_5/summarize_mined_ablations.py"))
    ablation_summary = ablation_reporter["summarize"](PROJECT_ROOT)
print("Leading development result:", ablation_summary["leader_family"], ablation_summary["leader_variant"])
""")
add("markdown", """
## Routing behaviour check

The optional local diagnostic compares saved routers across supplied-text and wording changes.
It is a development check; final test data stays sealed.
""")
add("code", """
diagnostic_path = PROJECT_ROOT / "artifacts/diagnostics/v1/summary.json"
if diagnostic_path.exists():
    diagnostic_summary = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    for name, result in diagnostic_summary.items():
        print(name, "accuracy:", round(result["accuracy"], 4),
              "complete families:", result["complete_families"], "/", result["families"])
else:
    print("Local diagnostic has not been run; see README for the command.")
""")
add("markdown", """
## Output

Combined candidates are in `data/integrated/queries.csv`.
Policy examples are available in `review_records`; recorded reviews are replayed above.
Reviews cover all existing records; labels remain model-reviewed, not human-verified.
Additional sources stay separate in `data/prepared/`, with source adaptations and route annotations.
Document labels are policy-derived; public-query labels are model-reviewed. Neither is human-verified.
The selected v1 pool is `data/training/v1/train.csv`; training and validation are in `data/development/v1/`.
Fit features and mine patterns using training only. Use validation to select settings; keep the separate test set sealed.
Prepared text features and transactions are in `artifacts/features/v1/`; mining results are in `artifacts/mining/v4/`.
Route rules and validation results are in `artifacts/arm/v1/`; the report is in `artifacts/arm/reports/v1/`.
Text-only baselines are in `artifacts/classifiers/text-v1/`; their report is in `artifacts/classifiers/reports/text-v1/`.
Mined-feature comparisons are in `artifacts/ablations/classifiers-v1/`; their report is in `artifacts/ablations/reports/v1/`.
Routing diagnostics are in `artifacts/diagnostics/v1/`; final testing follows development.
""")

notebook = {"cells": cells, "metadata": {
    "kernelspec": {"display_name": "Python (select project .venv)", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "file_extension": ".py", "mimetype": "text/x-python", "pygments_lexer": "ipython3"}},
    "nbformat": 4, "nbformat_minor": 5}
destination = ROOT / "notebooks" / "data_preparation.ipynb"
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Created {destination.name}: {len(cells)} cells")
