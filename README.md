# Query Route Mining

A data mining and predictive routing study for classifying assistant requests into `direct`, `internet`, or `rag` from `prompt` and `user_context` alone (no answers, dataset IDs, or reference metadata at inference time).

- **Course:** CS5010 / 25CS5002 (Analytics and Systems of Big Data)
- **Team Members:** Faraz Nezami (CS23I1031), Arpit Kumar Singh (CS23I1022), Abdur Rahim (CS23I1019), Ayush Mishra (CS23I1058)
- **Repository:** [https://github.com/ArpitKrSingh7/query-route-mining](https://github.com/ArpitKrSingh7/query-route-mining)
- **Final Deliverables:** [Combined Final Report (PDF)](reports/Query_Route_Mining_Final_Report.pdf) | [Mid-Sem LaTeX Paper (PDF)](reports/report.pdf) | [End-Sem LaTeX Source](reports/Query_Route_Mining_EndSem.tex) | [Markdown Summary](reports/Query_Route_Mining_Final_Report.md)

**Status:** Both **Mid-Semester** (Phases 1-6: data integration across 7 sources, SPMF FIM benchmark, CBA-inspired ARM, Sklearn TF-IDF baselines, 162 mined-feature ablations, 120-case routing diagnostic) and **End-Semester** (Phase 7 in **PySpark 3.5.3**: `FPGrowth`, Spark RDD `DIC`, `A-Close` CFI / `Pincer-Search` MFI + CFI rules, `KMeans`, `BisectingKMeans`, Spark RDD `DBSCAN`, Cosine `BRPLSH` / Jaccard `MinHashLSH` 5-NN, `DecisionTree`, `RandomForest`, `NaiveBayes`, `MultilayerPerceptron` FFN+BPN, and `Schema GA + Bucket-Brigade`) are implemented and verified end-to-end.

## End-Semester Summary (PySpark 3.5.3)

Every post-midsem task uses PySpark and introduces a new algorithm compared to the mid-semester baselines:

| Task | Mid-Sem Algorithm | New End-Sem Algorithm (PySpark) | Verified Result (Unseen Test / Metric) |
|---|---|---|---|
| Pattern Mining | SPMF FP-Growth, Eclat, LCMFreq; CBA ARM | PySpark `FPGrowth`, Spark RDD `DIC`, `A-Close` (CFI) & `Pincer-Search` (MFI) | 1,721 itemsets (`1.44s` FP-Growth, `1.35s` 4-partition DIC exact match); 1,343 CFI / 1,202 MFI; 197 CFI rules `0.8570` Test Macro F1 |
| Clustering | None | PySpark `KMeans`, `BisectingKMeans` (Hierarchical), Spark RDD `DBSCAN` | `KMeans (k=8)` Purity `0.8864` / Sil `0.2727`; `DBSCAN (eps=0.7)` 35 clusters, non-noise Sil `0.2794` / Purity `0.7347` |
| Similarity Measures | None | Cosine (`BRPLSH` / L2) & Jaccard (`MinHashLSH`) 5-NN | Cosine 5-NN: Val `94.29%`, Test `98.33%` (`0.9834` F1); Jaccard 5-NN: Val `95.54%`, Test `88.53%` |
| Classification | Sklearn LinearSVC, LogReg, ComplementNB | `MLP` (FFN+BPN), `NaiveBayes`, `RandomForest`, `DecisionTree`, `GA Bucket-Brigade` | PySpark `MLP`: `0.9623` Test Macro F1 (`0.9985` OvR AUC, `108/120` diag) vs. Mid-Sem LinearSVC `0.9355` |

<details>
<summary>Verified Classifier Evaluation Table (Validation 4,305 / Balanced Unseen Test 3,000 / Diagnostic 120)</summary>

| Model | Val Macro F1 | Test Acc (3k) | Test Macro F1 | Direct F1 | Internet F1 | RAG F1 | OvR AUC | Diag (/120) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PySpark `MLP` (FFN+BPN) | 0.9337 | 96.23% | **0.9623** | 0.9442 | 0.9681 | 0.9746 | 0.9985 | 108/120 |
| PySpark `NaiveBayes` | 0.8782 | 89.10% | **0.8901** | 0.8485 | 0.8300 | 0.9916 | 0.9809 | 115/120 |
| `GA Bucket-Brigade` (Schema GA) | 0.8745 | 87.30% | **0.8684** | 0.7784 | 0.9500 | 0.8768 | N/A | 109/120 |
| PySpark `RandomForest` | 0.9344 | 86.40% | **0.8641** | 0.8259 | 0.8145 | 0.9518 | 0.9960 | 104/120 |
| PySpark `DecisionTree` | 0.9250 | 84.97% | **0.8507** | 0.7964 | 0.8439 | 0.9119 | 0.8608 | 101/120 |
| Mid-Sem `LinearSVC` (TF-IDF) | 0.9660 | 93.60% | **0.9355** | 0.9120 | 1.0000 | 0.8944 | N/A | 98/120 |
| Mid-Sem `LogisticRegression` (TF-IDF) | 0.9644 | 93.10% | **0.9308** | 0.9054 | 0.9945 | 0.8924 | N/A | - |
| Mid-Sem `ComplementNB` (TF-IDF) | 0.9376 | 92.87% | **0.9286** | 0.8918 | 0.9496 | 0.9443 | N/A | - |

</details>

## Setup and End-Semester Reproduction

- **End-Sem PySpark runtime tested with:** Python `3.10.12`, `pyspark==3.5.3`, `scikit-learn==1.7.1`, `numpy==1.26.4`, `matplotlib`, and OpenJDK `11` (plus headless `google-chrome` for rendering screenshots and PDF).
- **Mid-Sem optional `.venv`:** Python `3.12+` with [requirements.txt](requirements.txt) / [pyproject.toml](pyproject.toml) (`scikit-learn==1.9.1`, `numpy==2.5.4`, `scipy==1.18.1`).

From a fresh checkout on Linux (recommended for PySpark + End-Sem reproduction):

```bash
git clone https://github.com/ArpitKrSingh7/query-route-mining.git
cd query-route-mining

# 1. Raw datasets, intermediate splits, and large artifacts stay excluded from Git.
#    Reconstruct the local Phase 3 pool (28,684 rows), 3,000-row balanced end-sem test set,
#    and 120-case diagnostic suite deterministically:
python3 -B scripts/phase_3/reconstruct_local_inputs.py

# 2. Run Mid-Sem split, feature prep, SPMF mining, ARM, text baselines, ablations, and diagnostics:
python3 -B scripts/phase_4/split_training_v1.py
python3 -B scripts/phase_4/prepare_features.py
python3 -B scripts/phase_5/setup_spmf.py --java "$(command -v java)"
python3 -B scripts/phase_5/benchmark_miners.py
python3 -B scripts/phase_5/build_route_rules.py
python3 -B scripts/phase_5/summarize_route_rules.py
python3 -B scripts/phase_5/train_text_baselines.py
python3 -B scripts/phase_5/summarize_text_baselines.py
python3 -B scripts/phase_5/prepare_mined_features.py
python3 -B scripts/phase_5/train_mined_ablations.py
python3 -B scripts/phase_5/summarize_mined_ablations.py
python3 -B scripts/phase_6/check_routing.py --examples data/development/diagnostic-v1/examples.json --output artifacts/diagnostics/v1

# 3. Run the End-Sem PySpark pipeline (Stages 1-5) and compile LaTeX + Markdown reports:
python3 -B scripts/phase_7_pyspark/run_endsem_pipeline.py
python3 -B scripts/phase_7_pyspark/generate_final_report.py
```

## Mid-Semester Windows Setup

For the original PowerShell Mid-Sem environment (Python `3.12+`):

```powershell
git clone https://github.com/ArpitKrSingh7/query-route-mining.git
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

`data/training/v1/train.csv` comes with `metadata.jsonl` and `audit.json`. The original pre-reconstruction Mid-Sem pool held 28,672 rows; `scripts/phase_3/reconstruct_local_inputs.py` yields **28,684 rows** (including the 12 supplied-evidence controls: 14,935 direct, 5,202 internet, 8,547 RAG across 21,435 dependency groups). Full source pools stay intact.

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

`data/development/v1/` holds the grouped split (**24,379 training rows** / **4,305 validation rows**, `15.01%`, under the reconstructed pool; 24,370 / 4,302 before adding the 12 controls inline), along with metadata, assignments, wording links, and a checksum audit. Existing dependency groups, repeated normalized questions, and detected lexical near-duplicates (`trigram Jaccard >= 0.85`) stay together.

Fit vocabulary, transformations and mined patterns on training only; select
settings using validation. Only `prompt` and `user_context` are input features.
The independent test set remains strictly outside development choices; Phase 5 and Phase 7 consume this split. Reruns verify identical outputs and refuse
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
for a completed build. Mined-feature comparisons follow below; balanced 3,000-row test comparison runs in Phase 7.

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
End-semester balanced test evaluation runs in `scripts/phase_7_pyspark/run_endsem_pipeline.py`.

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
- `scripts/phase_3/`: review routes, adapt source inputs, select the training pool, and deterministic local input reconstruction (`reconstruct_local_inputs.py`).
- `scripts/phase_4/`: grouped splits (`24,379 / 4,305`) and training-fitted feature preparation.
- `scripts/phase_5/`: SPMF FIM benchmark (`MiningRunner.java`), CBA ARM rules, text baselines, and 162 mined-feature ablations.
- `scripts/phase_6/`: 120-case routing behavior diagnostic (`check_routing.py`).
- `scripts/phase_7_pyspark/`: End-Semester **PySpark 3.5.3** pipeline (`spark_utils.py`, `spark_pattern_mining.py`, `spark_clustering_similarity.py`, `spark_classifiers_explain.py`, `run_endsem_pipeline.py`, `generate_final_report.py`).
- `evaluation/`: test set spec and routing diagnostic spec.
- `reports/`: Mid-Sem submission (`report.pdf`), End-Sem LaTeX source (`Query_Route_Mining_EndSem.tex`), merged LaTeX PDF (`Query_Route_Mining_Final_Report.pdf`), and Markdown summary (`Query_Route_Mining_Final_Report.md`).
- `scripts/tools/`: notebook generation and validation helpers.
- `notebooks/data_preparation.ipynb`: executable preparation walkthrough.
- `data/` & `artifacts/`: local datasets, SPMF jars, and generated logs/plots (excluded from Git).

Sources: [Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
and [FreshQA](https://github.com/freshllms/freshqa). The FreshQA download uses the
21 April 2026 sheet linked by its maintainers; its stored answers are historical.

Additional sources: [QASPER](https://huggingface.co/datasets/allenai/qasper)
(CC BY 4.0), [TAT-QA](https://github.com/NExTplusplus/TAT-QA) (CC BY 4.0),
[CRAG](https://github.com/facebookresearch/CRAG) (CC BY-NC 4.0), and
[FRAMES](https://huggingface.co/datasets/google/frames-benchmark) (Apache 2.0).
Original split identifiers and CRAG query timestamps remain in metadata.
