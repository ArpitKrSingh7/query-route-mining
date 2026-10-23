# Query Route Mining

A study of frequent itemset mining, association rules, and classification for
routing assistant requests to document retrieval, internet search, or a direct answer.

**Status:** preparation, routing annotations, selected training dataset v1,
grouped validation split and independent test set v1 are implemented.
All 17,103 existing records have recorded model reviews, including 20 preserved
exclusions. Labels are not human-verified. Training-only FIM, route rules,
text baselines and mined-feature comparisons are complete. Development checks of
supplied information and wording are next; final independent testing follows separately.

## Setup

Python 3.12+ is required for the listed dependencies; development has used Python 3.13.
From a new checkout:

```powershell
git clone https://github.com/farazn7/query-route-mining.git
cd query-route-mining
python -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
```

`requirements.txt` lists the notebook tools. The data scripts use the standard library.

## Prepare the data

Run from the repository root:

```powershell
& '.\.venv\Scripts\python.exe' -B scripts/phase_1/download_data.py
& '.\.venv\Scripts\python.exe' -B scripts/phase_1/clean_datasets.py
& '.\.venv\Scripts\python.exe' -B scripts/phase_1/prepare_columns.py
& '.\.venv\Scripts\python.exe' -B scripts/phase_2/integrate_datasets.py
```

These scripts use only Python's standard library, so installing requirements
is optional if you only need data preparation. Downloads remain in `data/raw/`,
cleaned copies in `data/cleaned/`, and separate annotation tables in `data/prepared/`.
The combined candidates are in `data/integrated/queries.csv`, with metadata and a
repeated-input review file alongside them. Raw and intermediate data directories
are excluded from Git. Preparation reruns preserve existing annotations.

The prepared tables share `id`, `prompt`, `user_context`, `route`, and `label_reason`.
Route labels initially remain blank. Answers and source annotations are stored in
companion metadata files, not classifier inputs.

Datasets, detailed review decisions and test construction inputs stay local.
Annotation, selection and notebook runs require those local inputs.

## Notebook

With both local integrated and synthetic tables available, run
`python -B scripts/phase_3/review_policy.py` from the project venv for the policy-review
summary; add `--json` to inspect full inputs and proposed decisions. This does not
change dataset labels. These authored review decisions are not automated labelling rules.

For the recorded label reviews, run
`python -B scripts/phase_3/review_labels.py` to validate and preview the resulting
counts. Add `--apply` to apply the recorded decisions to the existing tables.
The notebook also replays them. `label_reviews.csv` stores ID-linked decisions and
input fingerprints, not another copy of the prompts. Exclusions are recorded in
metadata; their route stays blank. Reviews are model-reviewed, not human-verified.
Current combined counts: 13,144 direct, 3,439 internet, 500 RAG and 20 exclusions.
These counts describe the existing combined dataset; its RAG examples are synthetic.
Additional source adaptations and route annotations remain in separate tables below.

Additional sources can be prepared separately:

```powershell
& '.\.venv\Scripts\python.exe' -B scripts/phase_1/download_additional_sources.py
& '.\.venv\Scripts\python.exe' -B scripts/phase_1/prepare_additional_sources.py --inspect
& '.\.venv\Scripts\python.exe' -B scripts/phase_1/prepare_additional_sources.py
& '.\.venv\Scripts\python.exe' -B scripts/phase_3/annotate_additional_sources.py --apply
```

QASPER, TAT-QA, CRAG and FRAMES use the same five columns in separate
`data/prepared/<source>.annotation.csv` files, with companion metadata and one
preparation audit. Raw archives stay compressed. QASPER/TAT-QA retain their questions
with explicit document-reference context added; their RAG labels follow that constraint.
CRAG/FRAMES have recorded model routing reviews. Labels are not human-verified.
They have not been merged into the existing dataset. CRAG's download is about 739 MB.

Counting all seven sources gives 42,210 eligible examples: 13,379 direct (31.70%),
6,734 internet (15.95%) and 22,097 RAG (52.35%). Another 20 existing rows remain
excluded. These are corpus counts, before grouped splitting or final selection.
TAT-QA supplies about 75% of RAG examples; source wording and domain bias still
require evaluation. No existing direct examples were trimmed.

## Training dataset v1

```powershell
& '.\.venv\Scripts\python.exe' -B scripts/phase_3/select_training_v1.py
```

The selected pool is `data/training/v1/train.csv`, with `metadata.jsonl` and
`audit.json` beside it. It contains 28,672 rows: 13,391 direct (46.70%), 6,734 internet
(23.49%) and 8,547 RAG (29.81%). Full source pools stay intact.

TAT-QA contributes 3,002 questions from 500 whole excerpt groups, stratified by
original split and question/evidence characteristics. Twelve checked counterparts
reuse original questions with actual source text supplied, producing direct examples.
The audit records selection exclusions, coverage, input hashes and output hashes.

This is the pool for grouped train/validation partitioning; the independent test
set is prepared separately. `training_group_id` keeps duplicate inputs, source
papers/excerpts, authored families and evidence counterparts together. Use only
`prompt` and `user_context` as input features. Labels remain model/policy-derived;
regular source wording and domain bias still need evaluation. Reruns preserve v1
and refuse to overwrite changed or partial outputs.

## Training and validation

```powershell
& '.\.venv\Scripts\python.exe' -B scripts/phase_4/split_training_v1.py
```

`data/development/v1/` contains 24,370 training rows and 4,302 validation rows
(15.004%), their metadata, assignments, wording links and a checksum audit. V1's
original pool stays intact. Existing dependency groups, repeated normalized
questions and detected lexical near-duplicates stay together. This screening
does not establish exhaustive paraphrase or whole-report independence.

Fit vocabulary, transformations and mined patterns on training only; select
settings using validation. Only `prompt` and `user_context` are input features.
The independent test set must remain outside development decisions. Mining and
classifier fitting have not started. Reruns verify identical outputs and refuse
to overwrite changed or partial files.

## Test set

The frozen test set has 3,000 examples, 1,000 per route. Its
[specification](evaluation/test-set-v1.md) and
[checksum manifest](evaluation/test-set-v1.manifest.json) are public; questions
and labels stay local. Use it only after development choices are frozen.

## Prepare features

```powershell
& '.\.venv\Scripts\python.exe' -B scripts/phase_4/prepare_features.py
```

Requires the `features` dependencies in `pyproject.toml` and the local development
split. Settings are in `scripts/phase_4/feature_config.json`. Training fits the
transaction vocabulary and word/character TF-IDF; validation is transform-only.
Outputs and checksums stay in `artifacts/features/v1/`. Targets and row IDs are
separate from features. Feature preparation itself runs no mining or classifiers.

## Compare miners

After approving the local SPMF download, provide an existing JDK executable:

```powershell
& '.\.venv\Scripts\python.exe' -B scripts/phase_5/setup_spmf.py --java 'C:\path\to\jdk\bin\java.exe'
& '.\.venv\Scripts\python.exe' -B scripts/phase_5/benchmark_miners.py
```

SPMF stays in `.venv/tools/spmf/`. The comparison uses training transactions only:
LCMFreq, FP-Growth and Eclat, support counts 250/100/50/25, maximum length three,
and three repetitions. It checks matching patterns/supports and records time,
peak process memory and failures. Settings are in `scripts/phase_5/spmf_config.json`;
results stay in `artifacts/mining/`. Class association rules follow below.
Local bounded-search corrections for FP-Growth/Eclat and regression checks are recorded in the mining audit.
LCMFreq's input buffer is sized to the longest training transaction. The comparison
selects FP-Growth as the practical default; Eclat cross-checks all pattern pools.
LCMFreq timed out at count 25; partial outputs are excluded. Verified results and
the short report are in `artifacts/mining/v4/` and `artifacts/mining/reports/v4/`.

Build route rules, select thresholds on validation, then verify and summarize:

```powershell
& '.\.venv\Scripts\python.exe' -B scripts/phase_5/build_route_rules.py
& '.\.venv\Scripts\python.exe' -B scripts/phase_5/verify_route_rules.py
& '.\.venv\Scripts\python.exe' -B scripts/phase_5/summarize_route_rules.py
```

Rules use training-only joint support, confidence, lift and group counts. The
48-setting validation search builds an ordered ARM-only baseline with a training
majority fallback. This is a bounded CBA-inspired variant. Settings are in
`scripts/phase_5/arm_config.json`; local results are in `artifacts/arm/v1/` and
`artifacts/arm/reports/v1/`. Existing outputs are immutable; use
`build_route_rules.py --verify` to check a completed build.

## Compare text classifiers

```powershell
& '.\.venv\Scripts\python.exe' -B scripts/phase_5/train_text_baselines.py
& '.\.venv\Scripts\python.exe' -B scripts/phase_5/verify_text_baselines.py
& '.\.venv\Scripts\python.exe' -B scripts/phase_5/summarize_text_baselines.py
```

LinearSVC, L2 logistic regression and ComplementNB use the same frozen TF-IDF
features. Six settings per family are fitted on training; validation selects one
per family. Settings are in `scripts/phase_5/text_baseline_config.json`. Local
models/results are in `artifacts/classifiers/text-v1/`; reports are in
`artifacts/classifiers/reports/text-v1/`. Use `train_text_baselines.py --verify`
for a completed build. Mined-feature comparisons are below; final testing follows separately.

## Compare mined features

```powershell
& '.\.venv\Scripts\python.exe' -B scripts/phase_5/prepare_mined_features.py
& '.\.venv\Scripts\python.exe' -B scripts/phase_5/verify_mined_features.py
& '.\.venv\Scripts\python.exe' -B scripts/phase_5/train_mined_ablations.py
& '.\.venv\Scripts\python.exe' -B scripts/phase_5/verify_mined_ablations.py
& '.\.venv\Scripts\python.exe' -B scripts/phase_5/summarize_mined_ablations.py
```

Compare text plus patterns, rule conditions, both and raw-feature controls.
FIM conditions are selected from training only; ARM reuses the earlier selected
bank. Nine feature variants use the same classifier grid. Settings are in
`scripts/phase_5/ablation_config.json`; results stay in `artifacts/ablations/`.
Builders preserve existing versions; use `--verify` for completed outputs.
Final test evaluation follows development checks.

## Check routing behaviour

```powershell
& '.\.venv\Scripts\python.exe' -B scripts/phase_6/check_routing.py --examples data/development/diagnostic-v1/examples.json --output artifacts/diagnostics/v1
```

Uses local development examples and saved models; does not retrain. Reports compare
correctness, paraphrases and changes in supplied information. Examples and detailed
results remain local. This targeted check is separate from the frozen final test.

## Run the notebook

```powershell
& '.\.venv\Scripts\python.exe' -m jupyterlab
```

Open [data_preparation.ipynb](notebooks/data_preparation.ipynb), select the
project's `.venv` kernel, and run its cells in order. It covers the same preparation
workflow. The notebook-processing cells have been checked with a Python runner;
a fresh Jupyter installation has not been tested in this project.

## Layout

- `scripts/phase_1/`: download, clean, and prepare the datasets.
- `scripts/phase_2/`: integrate the prepared tables and review metadata.
- `scripts/phase_3/`: review routes, adapt source inputs and select the training pool.
- `scripts/phase_4/`: grouped splits and training-fitted feature preparation.
- `scripts/phase_5/`: FIM, route rules, text classifiers and validation checks.
- `scripts/tools/`: notebook generation and validation helpers.
- `notebooks/data_preparation.ipynb`: one executable walkthrough.
- `data/`: local datasets and generated outputs, excluded from Git.

Sources: [Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
and [FreshQA](https://github.com/freshllms/freshqa). The FreshQA download uses the
21 April 2026 sheet linked by its maintainers; its stored answers are historical.

Additional sources: [QASPER](https://huggingface.co/datasets/allenai/qasper)
(CC BY 4.0), [TAT-QA](https://github.com/NExTplusplus/TAT-QA) (CC BY 4.0),
[CRAG](https://github.com/facebookresearch/CRAG) (CC BY-NC 4.0), and
[FRAMES](https://huggingface.co/datasets/google/frames-benchmark) (Apache 2.0).
Original split identifiers and CRAG query timestamps remain in metadata.
