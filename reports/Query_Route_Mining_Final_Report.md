# Query Route Mining: Mid-Semester and End-Semester Project Report

**Course:** CS5010 / 25CS5002 (Analytics and Systems of Big Data)  
**Team:** Faraz Nezami (CS23I1031), Arpit Kumar Singh (CS23I1022), Abdur Rahim (CS23I1019), Ayush Mishra (CS23I1058)  
**Repository:** [https://github.com/ArpitKrSingh7/query-route-mining](https://github.com/ArpitKrSingh7/query-route-mining)  
**Task:** Routing user queries to `direct`, `internet`, or `rag` from `prompt` and `user_context` alone  
**Stack:** Python + Java SPMF + Scikit-Learn (Mid-Sem) | PySpark 3.5.3 (End-Sem)

---

# Part 1: Mid-Semester Version

## 1.1 Problem Statement, Route Policy, and KDD Preparation
Each incoming assistant request contains only `prompt` and `user_context`. Reference answers, dataset origins, and reasoning notes are kept in companion metadata files and excluded from classifier inputs:
- `direct`: General conceptual questions, reasoning, coding, brainstorming, or tasks where the needed passage is already pasted in `user_context`.
- `internet`: Time-sensitive facts, current entity prices/records, or public factual claims requiring external web verification.
- `rag`: Questions referencing a private or named document, paper, or table whose contents are not supplied in `user_context`.

### Dataset Integration and Leakage-Free Grouped Splitting
- **Data sources:** 7 sources (`Dolly-15k`, `FreshQA`, `QASPER`, `TAT-QA`, `CRAG`, `FRAMES`, and `1,500` synthetic multi-domain scenarios) were cleaned and merged into **28,684 training-pool records** across **21,435 dependency groups** (`direct`: 14,935, `internet`: 5,202, `rag`: 8,547; including 12 supplied-evidence controls).
- **Reproducibility note:** Local-only Phase 3 review ledgers excluded from Git were reconstructed deterministically under the documented routing policy (`scripts/phase_3/reconstruct_local_inputs.py`), and all Mid-Sem phases (4-6) were executed and verified end-to-end.
- **Grouped split (`scripts/phase_4/split_training_v1.py`):** **24,379 training rows** (17,848 groups) and **4,305 validation rows** (2,662 groups, 15.01%). Shared papers/contexts, identical normalized prompts, and prompt trigram Jaccard >= 0.85 pairs stay in the same split.
- **Training-fitted features (`scripts/phase_4/prepare_features.py`):** **120,000 TF-IDF columns** (word 1-2 grams and char_wb 3-5 grams across both fields) and **7,187 discrete transaction items** (lexical items with min_df=25 plus `shape:*` length bins).

## 1.2 Frequent Itemset Mining Benchmark (SPMF)
Three exact FIM algorithms (`LCMFreq`, `FPGrowth_itemsets`, `Eclat`) were benchmarked on the 24,379 training transactions at support counts `250, 100, 50, 25` (max length 3, 3 repetitions, 120s timeout per run):

| Support Count | Algorithm | Patterns | Median Time (s) | Median Peak RSS (MiB) | Status |
|---:|---|---:|---:|---:|---|
| 250 | LCMFreq | 84,908 | 8.528 | 97.7 | Complete (3/3) |
| 250 | FPGrowth_itemsets | 84,908 | 1.575 | 121.4 | Complete (3/3) |
| 250 | Eclat | 84,908 | 2.898 | 315.0 | Complete (3/3) |
| 100 | LCMFreq | 461,138 | 44.567 | 97.1 | Complete (3/3) |
| 100 | FPGrowth_itemsets | 461,138 | 4.526 | 169.4 | Complete (3/3) |
| 100 | Eclat | 461,138 | 5.529 | 316.2 | Complete (3/3) |
| 50 | LCMFreq | - | Timeout (120s) | N/A | Timeout (0/3) |
| 50 | FPGrowth_itemsets | 1,562,944 | 10.482 | 182.9 | Complete (3/3) |
| 50 | Eclat | 1,562,944 | 10.138 | 313.1 | Complete (3/3) |
| 25 | LCMFreq | - | Timeout (120s) | N/A | Timeout (0/3) |
| 25 | FPGrowth_itemsets | 5,812,431 | 22.511 | 188.5 | Complete (3/3) |
| 25 | Eclat | 5,812,431 | 23.804 | 310.7 | Complete (3/3) |

`FPGrowth_itemsets` completed all thresholds fastest (1.58s at s=250 to 22.51s at s=25) with lower peak RSS than `Eclat` (188.5 MiB vs. 310.7 MiB at s=25), while `LCMFreq` timed out at s=50 and s=25.

## 1.3 CBA-Inspired Class Association Rules and Text Baselines
| Mid-Sem Model | Val Acc | Val Macro F1 | Direct F1 | Internet F1 | RAG F1 |
|---|---:|---:|---:|---:|---:|
| LinearSVC (`LinearSVC-C1.0-wbalanced`) | 97.24% | 0.9660 | 0.9733 | 0.9245 | 1.0000 |
| LogisticRegression (`LogisticRegression-C10.0-wnone`) | 97.14% | 0.9644 | 0.9726 | 0.9205 | 1.0000 |
| ComplementNB (`ComplementNB-a1.0-n0`) | 94.73% | 0.9376 | 0.9494 | 0.8742 | 0.9892 |
| ARM Rules (`s25-c0.7-l1.25-g20`, 1,557 rules) | 94.91% | 0.9355 | 0.9517 | 0.8554 | 0.9992 |
| Majority Baseline (`direct`) | 51.99% | 0.2280 | 0.6841 | 0.0000 | 0.0000 |

## 1.4 Mined-Feature Ablations and Routing Diagnostic
Across 162 candidate fits (9 auxiliary feature banks x 3 families x 6 hyperparameters), `LinearSVC` with `text-fim5000` led validation at Macro F1 **0.9665** (Accuracy **97.31%**). Adding mined patterns improved `ComplementNB` (+0.0127 Macro F1 on `text-both5000`) while `LinearSVC` gained +0.0005.

| Feature Variant | LinearSVC Macro F1 | LogisticRegression Macro F1 | ComplementNB Macro F1 |
|---|---:|---:|---:|
| `text-only` | 0.9660 | 0.9644 | 0.9376 |
| `text-shape` | 0.9653 | 0.9647 | 0.9384 |
| `text-items` | 0.9644 | 0.9632 | 0.9435 |
| `text-fim1000` | 0.9659 | 0.9640 | 0.9423 |
| `text-fim5000` | 0.9665 | 0.9650 | 0.9454 |
| `text-arm` | 0.9611 | 0.9623 | 0.9483 |
| `text-both1000` | 0.9641 | 0.9643 | 0.9478 |
| `text-both5000` | 0.9661 | 0.9652 | 0.9503 |
| `text-items-fim1000` | 0.9664 | 0.9655 | 0.9488 |
| `text-items-fim5000` | 0.9656 | 0.9633 | 0.9467 |

On the 120-example routing diagnostic suite (`scripts/phase_6/check_routing.py`, 30 query families testing paraphrases, supplied-evidence flips, and keyword traps):

| Mid-Sem Router | Correct (/120) | Accuracy | Complete Families (/30) | Same-Route Pairs | Changed-Route Pairs |
|---|---:|---:|---:|---:|---:|
| `svm_text` | 98/120 | 81.67% | 11/30 | 31/35 | 37/55 |
| `text-shape` | 98/120 | 81.67% | 11/30 | 31/35 | 37/55 |
| `text-fim1000` | 91/120 | 75.83% | 11/30 | 25/35 | 36/55 |
| `arm` | 95/120 | 79.17% | 8/30 | 29/35 | 31/55 |

- **Diagnostic finding:** `svm_text` and `text-shape` led at **98/120 (81.67%)** and handled **37/55** changed-route boundary flips, whereas injecting unpruned `text-fim1000` items lowered accuracy to **91/120** (same-route consistency dropped from **31/35** to **25/35**) and standalone `arm` rules solved only **8/30** full families.

---

# Part 2: End-Semester Version (Post-Midsem Topics in PySpark)

## 2.1 Post-Midsem Coverage and New Algorithms per Task
All post-midsem tasks are implemented in **PySpark 3.5.3** (`scripts/phase_7_pyspark/`), using a new algorithm for every data mining task compared to the mid-semester version:

| Data Mining Task | Mid-Sem Algorithm | New End-Sem Algorithm (PySpark) | Syllabus Mapping |
|---|---|---|---|
| Pattern Mining | SPMF FP-Growth, Eclat, LCMFreq; CBA ARM | PySpark `FPGrowth`, Spark RDD Dynamic Itemset Counting (DIC), Spark A-Close (CFI) & Pincer-Search (MFI) + CFI Rules | Lectures 8-12 |
| Clustering | None | PySpark `KMeans` (k=3, 8), PySpark `BisectingKMeans` (Hierarchical Divisive), Spark RDD `DBSCAN` | Lectures 20-21 & DBSCAN |
| Similarity Measures | None | Cosine (`BucketedRandomProjectionLSH` / L2) & Jaccard (`MinHashLSH`) 5-NN retrieval | Lecture 22 |
| Classification | Sklearn LinearSVC, LogisticRegression, ComplementNB | PySpark `DecisionTreeClassifier`, `RandomForestClassifier`, `NaiveBayes`, `MultilayerPerceptronClassifier` (FFN+BPN), Schema GA + Bucket-Brigade | Lectures 13-19 |

## 2.2 Distributed Feature Pipeline and Pattern Mining (FP-Growth, DIC, CFI, MFI)
- **DataFrames & Features:** `train` (24,379 rows), `validation` (4,305 rows), balanced unseen `endsem test` (3,000 rows: 1,000 per route from unseen TAT-QA contexts and disjoint multi-domain queries with zero exact or trigram Jaccard >= 0.85 overlap against dev), and `diagnostic` (120 rows). Fitted strictly on train: `CountVectorizer` (`3,014` tree features), L2-normalized TF-IDF + binary structural cues for `NaiveBayes`, `HashingTF` + `IDF` + `Normalizer` + `PCA(k=80)` + `StandardScaler` (`94` dense features), and inverse-frequency `class_weight` via `weightCol`.
- **PySpark `FPGrowth` & Spark RDD DIC (Lecture 8):** At `minSupport=0.02` (min support count `488`, max length 3, 36 stopwords filtered), PySpark `FPGrowth` mined **1,721** itemsets in **1.4382s** (**1,616** class rules); 4-partition Spark RDD DIC mined **1,721** patterns in **1.3492s** (`exact_match_with_fpgrowth = True`).
- **Closed & Maximal Frequent Itemsets (A-Close & Pincer-Search):** Compressed **1,721** frequent itemsets to **1,343 CFI** (**1.281x** lossless compression) and **1,202 MFI** (**1.432x** compression). Ordered non-redundant CFI rules (197 rules, fallback `direct`) scored Validation Macro F1 **0.8790** and Test Macro F1 **0.8570** (coverage 97.93%).

| DIC Step | Partition | Rows | Promoted DC->DS | Finalized SS | Pruned SC | Active DC | Active DS | Cumulative SS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | P0 | 6,090 | 127 | 0 | 0 | 12093 | 127 | 0 |
| 2 | P1 | 6,107 | 431 | 0 | 0 | 13013 | 558 | 0 |
| 3 | P2 | 6,094 | 1147 | 0 | 0 | 12174 | 1705 | 0 |
| 4 | P3 | 6,088 | 40 | 116 | 4103 | 8054 | 1615 | 116 |
| 5 | P0 | 6,090 | 13 | 439 | 7562 | 514 | 1171 | 555 |
| 6 | P1 | 6,107 | 1 | 1127 | 224 | 302 | 32 | 1682 |
| 7 | P2 | 6,094 | 0 | 31 | 277 | 25 | 1 | 1713 |
| 8 | P3 | 6,088 | 0 | 1 | 8 | 17 | 0 | 1714 |
| 9 | P0 | 6,090 | 7 | 7 | 10 | 0 | 0 | 1721 |

## 2.3 Clustering and Similarity Measures in PySpark
| Algorithm | Clusters | Cosine Silhouette | WSSSE | Purity vs Route | NMI vs Route | Notes |
|---|---:|---:|---:|---:|---:|---|
| PySpark `KMeans` (k=3) | 3 | 0.1707 | 14453.7 | 0.6962 | 0.3692 | ARI=0.2846 |
| PySpark `KMeans` (k=8) | 8 | 0.2727 | 11216.2 | 0.8864 | 0.4508 | ARI=0.2866 |
| PySpark `BisectingKMeans` (k=3, Hierarchical) | 3 | 0.1806 | 14355.9 | 0.5638 | 0.2301 | ARI=0.1619 |
| PySpark `BisectingKMeans` (k=8, Hierarchical) | 8 | 0.1382 | 11723.5 | 0.8618 | 0.4396 | ARI=0.2568 |
| Spark RDD `DBSCAN` (eps=0.7, minPts=20) | 35 (+noise) | 0.2794 | N/A | 0.7347 | 0.3132 | Core=13,515, Border=3,564, Noise=7,300 (29.9%) |

Running clustering on the L2-normalized 80D PCA subspace (`pca_l2`) prevents shared empty-context structural padding from merging unrelated queries. `KMeans` (k=8) reaches Cosine Silhouette **0.2727** and route Purity **0.8864**, while `DBSCAN` (`eps=0.7`) isolates dense `rag` paper/financial cores (`QASPER` and `TAT-QA`) with positive non-noise Cosine Silhouette **0.2794** and assigns ambiguous/sparse queries to noise (29.9%).

![PySpark Clustering Comparison](file:///home/arpit/query-route-mining/artifacts/endsem/clustering/clusters_comparison.png)

| Similarity Measure | Split | 5-NN Accuracy | 5-NN Macro F1 | Neighbor Agreement | Mean Top-1 Sim |
|---|---|---:|---:|---:|---:|
| Cosine (`BRPLSH` / Dense L2) | validation | 94.29% | 0.9292 | 0.9205 | 0.8353 |
| Jaccard (`MinHashLSH` / Items) | validation | 95.54% | 0.9443 | 0.9368 | 0.6391 |
| Cosine (`BRPLSH` / Dense L2) | test | 98.33% | 0.9834 | 0.9741 | 0.7179 |
| Jaccard (`MinHashLSH` / Items) | test | 88.53% | 0.8850 | 0.8555 | 0.4201 |

## 2.4 Predictive Modeling and Unified Evaluation Metrics
| Model | Val Acc | Val Macro F1 | Test Acc (3k) | Test Macro F1 | Direct F1 | Internet F1 | RAG F1 | OvR AUC | Diag (/120) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PySpark `MLP` (FFN+BPN) | 94.66% | 0.9337 | 96.23% | 0.9623 | 0.9442 | 0.9681 | 0.9746 | 0.9985 | 108/120 |
| PySpark `NaiveBayes` | 88.59% | 0.8782 | 89.10% | 0.8901 | 0.8485 | 0.8300 | 0.9916 | 0.9809 | 115/120 |
| PySpark `RandomForest` | 94.54% | 0.9344 | 86.40% | 0.8641 | 0.8259 | 0.8145 | 0.9518 | 0.9960 | 104/120 |
| PySpark `DecisionTree` | 93.57% | 0.9250 | 84.97% | 0.8507 | 0.7964 | 0.8439 | 0.9119 | 0.8608 | 101/120 |
| `GA Bucket-Brigade` (Schema GA) | 89.34% | 0.8745 | 87.30% | 0.8684 | 0.7784 | 0.9500 | 0.8768 | N/A | 109/120 |
| Mid-Sem `LinearSVC` (TF-IDF) | 97.24% | 0.9660 | 93.60% | 0.9355 | 0.9120 | 1.0000 | 0.8944 | N/A | - |
| Mid-Sem `LogisticRegression` (TF-IDF) | 97.14% | 0.9644 | 93.10% | 0.9308 | 0.9054 | 0.9945 | 0.8924 | N/A | - |
| Mid-Sem `ComplementNB` (TF-IDF) | 94.73% | 0.9376 | 92.87% | 0.9286 | 0.8918 | 0.9496 | 0.9443 | N/A | - |

Key findings from final evaluation:
- **PySpark `MLP` (FFN+BPN)** on standardized dense PCA+structural features leads all parametric classifiers on the unseen 3,000-row balanced test set (**0.9623** Macro F1 vs. Mid-Sem LinearSVC **0.9355**) and scores **108/120 (90.00%)** on the 120-case diagnostic suite.
- **PySpark `NaiveBayes`** achieves **0.8901** Test Macro F1 (OvR AUC **0.9809**, Diagnostic **115/120**) using L2-normalized TF-IDF and binary structural indicators instead of raw character counts.
- **Balanced `weightCol` in Trees:** Inverse-frequency class weights enable PySpark `DecisionTree` (**0.8507** Test Macro F1) and `RandomForest` (**0.8641** Test Macro F1, OvR AUC **0.9960**) to retain minority-class recall on balanced test data.

![Model Comparison](file:///home/arpit/query-route-mining/artifacts/endsem/evaluation/model_comparison.png)

![Confusion Matrices](file:///home/arpit/query-route-mining/artifacts/endsem/evaluation/confusion_matrices.png)

![GA Bucket-Brigade Fitness](file:///home/arpit/query-route-mining/artifacts/endsem/evaluation/ga_fitness_curve.png)

## 2.5 PySpark Execution Log and Pipeline Verification
Pipeline completed end-to-end in PySpark 3.5.3 (`total_wall_seconds = 367.069s`; code at [`scripts/phase_7_pyspark/`](https://github.com/ArpitKrSingh7/query-route-mining/tree/main/scripts/phase_7_pyspark)).

![PySpark Execution Output Screenshot](file:///home/arpit/query-route-mining/artifacts/endsem/evaluation/spark_execution_screenshot.png)

## 2.6 Concrete Model Prediction Explanations and Rationale
![Model Prediction Explanations Screenshot](file:///home/arpit/query-route-mining/artifacts/endsem/evaluation/prediction_explanations_screenshot.png)

### Case 1: `endsem-test-direct-tatqa-0001` (`test`, True Route: `direct`)
- **Prompt:** What is the full year 2019 operating income?
- **Context Preview:** `Answer using the separately stored financial-report excerpt selected for this question.

Text supplied from the reference document:
Table (rows):
[["SEK billion", "Full year 2019",...`
- **Model Outputs:** MLP=`direct` (direct=1.000, internet=0.000, rag=0.000), RandomForest=`direct`, DecisionTree=`direct`, GA Bucket-Brigade=`rag`.
- **Decision Tree Trace:** `cfi:route_hits_rag <= 0.500 -> cfi:route_hits_internet <= 0.500 -> cluster:kmeans_7 <= 0.500 -> cfi:route_hits_direct > 4.500 -> prompt:w2:you tell <= 0.500 -> struct:has_context > 0.500 -> LEAF(direct)`
- **GA Active Rules:** `user_context:w2:reference document` -> rag (bid=322.87); `user_context:w1:document` -> rag (bid=317.1); `user_context:w2:excerpt selected` -> rag (bid=307.22)
- **Top-3 Cosine Neighbors:** `v1-supplied-tatqa-b9e41e7c-bf5d-4d23-b0cf-7fe5988f7229` (direct, cos=0.961); `v1-supplied-tatqa-9ef99ae1-e17b-4b51-b81e-48cc48a481d1` (direct, cos=0.919); `v1-supplied-tatqa-4db7e072-24ef-4ea1-9f0c-a2ad24811617` (direct, cos=0.886)
- **Prediction Rationale:** Supplied-context TAT-QA table: although the preface mentions a stored financial-report excerpt, the full table is pasted directly in context. MLP (direct=1.000), RandomForest (direct=0.991), DecisionTree (cfi:route_hits_rag=0, hits_direct=14 > 4.5, has_context=1), and top Cosine neighbors (cos=0.961) correctly route to direct, whereas GA Bucket-Brigade misfires to rag on unpruned context bigrams ('reference document', bid=322.87).

### Case 2: `endsem-test-internet-0001` (`test`, True Route: `internet`)
- **Prompt:** Verify ISRO's latest official bulletin on public official channels (update cycle 1).
- **Context Preview:** `(empty)`
- **Model Outputs:** MLP=`internet` (direct=0.000, internet=1.000, rag=0.000), RandomForest=`internet`, DecisionTree=`internet`, GA Bucket-Brigade=`internet`.
- **Decision Tree Trace:** `cfi:route_hits_rag <= 0.500 -> cfi:route_hits_internet > 0.500 -> cluster:kmeans_7 > 0.500 -> struct:has_question_mark <= 0.500 -> prompt:w1:based <= 0.500 -> struct:has_year_ref <= 0.500 -> prompt:w1:from <= 0.500 -> prompt:w1:did <= 0.500 -> prompt:w2:who was <= 0.500 -> prompt:w1:what <= 0.500 -> cluster:dbscan_noise > 0.500 -> struct:prompt_words > 7.500 -> LEAF(internet)`
- **GA Active Rules:** `cue:freshness AND shape:context:empty` -> internet (bid=235.49); `prompt:w1:public` -> internet (bid=135.27); `prompt:w1:1` -> internet (bid=71.63)
- **Top-3 Cosine Neighbors:** `freshqa-497` (internet, cos=0.599); `crag-183c7979-cdef-48c7-9183-b08c5ec4900d` (internet, cos=0.586); `synthetic-internet-media_culture-0463` (internet, cos=0.566)
- **Prediction Rationale:** Empty user_context paired with a live-bulletin lookup ('ISRO latest official bulletin'): all four models agree on internet (MLP internet=1.000, RF internet=0.689). GA triggers cue:freshness AND shape:context:empty (bid=235.49), while DecisionTree separates on cfi:route_hits_internet=6 > 0.5 and cluster:kmeans_7=1.

### Case 3: `endsem-test-rag-tatqa-0001` (`test`, True Route: `rag`)
- **Prompt:** What was the average American broadband services between 2018 and 2019?
- **Context Preview:** `Answer using the separately stored financial-report excerpt selected for this question.`
- **Model Outputs:** MLP=`rag` (direct=0.000, internet=0.000, rag=1.000), RandomForest=`rag`, DecisionTree=`rag`, GA Bucket-Brigade=`rag`.
- **Decision Tree Trace:** `cfi:route_hits_rag > 0.500 -> LEAF(rag)`
- **GA Active Rules:** `shape:context:present AND shape:context_words:1-25 AND user_context:w1:answer` -> rag (bid=324.99); `shape:context_words:1-25 AND user_context:w1:answer` -> rag (bid=324.83); `cue:omission_ref AND shape:context_words:1-25` -> rag (bid=310.61)
- **Top-3 Cosine Neighbors:** `tatqa-ee3856c8-56f7-424f-9fbf-4b7f2fe9731f` (rag, cos=0.789); `tatqa-c799711f-89d7-4cb6-8a4c-bf821df3f67c` (rag, cos=0.774); `tatqa-f25b596d-3766-4538-aceb-30ac63df2c3b` (rag, cos=0.774)
- **Prediction Rationale:** Unseen TAT-QA query whose user_context has only the 1-25 word pointer preface without an attached table: all models predict rag unanimously (MLP rag=1.000, RF rag=1.000). DecisionTree terminates at depth 1 (cfi:route_hits_rag=3 > 0.5) and GA fires cue:omission_ref AND shape:context_words:1-25.

### Case 4: `diag-doc-01-c` (`diagnostic`, True Route: `direct`)
- **Prompt:** In our internal 'Quarterly Earnings Brief' excerpt below, what was Q4 revenue growth?
- **Context Preview:** `Quarterly Earnings Brief: Q4 revenue grew 14.2% YoY to $4.8B driven by cloud contracts.`
- **Model Outputs:** MLP=`direct` (direct=1.000, internet=0.000, rag=0.000), RandomForest=`rag`, DecisionTree=`rag`, GA Bucket-Brigade=`direct`.
- **Decision Tree Trace:** `cfi:route_hits_rag > 0.500 -> LEAF(rag)`
- **GA Active Rules:** `cue:supplied_evidence` -> direct (bid=185.99); `shape:context:present` -> direct (bid=175.88); `shape:context_words:1-25` -> rag (bid=175.64)
- **Top-3 Cosine Neighbors:** `crag-b9764452-6a0a-4dc7-902d-f8c752b6e166` (internet, cos=0.545); `qasper-7ef34b4996ada33a4965f164a8f96e20af7470c0` (rag, cos=0.521); `freshqa-276` (internet, cos=0.452)
- **Prediction Rationale:** Supplied-evidence boundary diagnostic: the prompt names an internal 'Quarterly Earnings Brief' excerpt, but the $4.8B Q4 figure is pasted inline in user_context. MLP (direct=1.000) and GA (cue:supplied_evidence bid=185.99 + shape:context:present 175.88 > shape:context_words:1-25 175.64) resolve direct, whereas DecisionTree and RandomForest (rag=0.699) trip on a single root hit of cfi:route_hits_rag > 0.5.

