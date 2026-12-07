# Query Route Mining: Mid-Semester and End-Semester Project Report

**Course:** CS5010 / 25CS5002 (Analytics and Systems of Big Data)  
**Team 39:** Faraz Nezami (CS23I1031), Arpit Kumar Singh (CS23I1022), Abdur Rahim (CS23I1019), Ayush Mishra (CS23I1058)  
**Repository:** [https://github.com/ArpitKrSingh7/query-route-mining](https://github.com/ArpitKrSingh7/query-route-mining)  
**Mid-Semester PDF:** [`reports/report.pdf`](reports/report.pdf) (Pages 1-12 of `Query_Route_Mining_Final_Report.pdf`)  
**End-Semester Stack:** PySpark 3.5.3 + Schema GA / Bucket-Brigade

---

# Part I: Mid-Semester Submission Summary (`reports/report.pdf`, Pages 1-12)

The verbatim 12-page Mid-Semester LaTeX paper (`reports/report.pdf`) forms Pages 1-12 of the combined PDF submission, covering KDD formulation (`direct`, `internet`, `rag`), SPMF frequent itemset benchmarking (`FP-Growth`, `Eclat`, `LCMFreq`), bounded class-association rules, sparse TF-IDF linear baselines, relationship-FIM ablations (`SVM + relationship FIM` 0.6834 vs. individual-item control 0.614), `MiniLM-L12-H384` cross-encoder comparison (`CE+FIM` 0.7585 source F1), and behavioral error analysis on controlled sufficiency/conflict suites.

---

# Part II: End-Semester Extension in PySpark 3.5.3 (Pages 13+)

## Section 9: Architecture, Feature Pipeline, and Post-Midsem Mapping
- **DataFrames & Split:** Reconstructed public v1 pool via `scripts/phase_3/reconstruct_local_inputs.py` yields **28,684** rows (24,379 train / 4,305 val across 21,435 groups), evaluated against the balanced unseen **3,000-row test set** (1,000 per route) and **120-case diagnostic suite**.
- **PySpark Transformers:** `RegexTokenizer` + `NGram(2)` + `CountVectorizer` (`3,014` tree features), L2-normalized TF-IDF + binary structural indicators for `NaiveBayes`, `HashingTF` + `IDF` + `Normalizer` + `PCA(k=80)` + `StandardScaler` (`94` dense features), and train-only inverse-frequency `class_weight`.

## Section 10: Post-Midsem Pattern Mining (`FPGrowth`, `DIC`, `A-Close CFI`, `Pincer MFI`)
- PySpark `FPGrowth` (`minSupport=0.02`) mined **1,721** itemsets in **1.4382s** and **1,616** class rules.
- 4-partition Spark RDD `DIC` (threshold `488`) mined **1,721** patterns in **1.3492s** (`exact_match_with_fpgrowth = True`).
- `CFI` / `MFI`: **1,343 CFI** (**1.281x** lossless compression) and **1,202 MFI** (**1.432x** compression); 197 ordered CFI rules scored Val Macro F1 **0.8790** and Test Macro F1 **0.8570**.

## Section 11: Clustering (`KMeans`, `BisectingKMeans`, `DBSCAN`) & 5-NN Similarity
| Algorithm | Clusters | Cos. Sil | WSSSE | Purity | NMI | Notes |
|---|---:|---:|---:|---:|---:|---|
| PySpark `KMeans` (k=3) | 3 | 0.1707 | 14453.7 | 0.6962 | 0.3692 | ARI=0.2846 |
| PySpark `KMeans` (k=8) | 8 | 0.2727 | 11216.2 | 0.8864 | 0.4508 | ARI=0.2866 |
| PySpark `BisectingKMeans` (k=3) | 3 | 0.1806 | 14355.9 | 0.5638 | 0.2301 | ARI=0.1619 |
| PySpark `BisectingKMeans` (k=8) | 8 | 0.1382 | 11723.5 | 0.8618 | 0.4396 | ARI=0.2568 |
| Spark RDD `DBSCAN` (eps=0.7, minPts=20) | 35 (+noise) | 0.2794 | N/A | 0.7347 | 0.3132 | Noise=7,300 (29.9%) |

| Similarity Measure | Split | 5-NN Acc | 5-NN Macro F1 | Neighbor Agree | Mean Top-1 Sim |
|---|---|---:|---:|---:|---:|
| Cosine (`BRPLSH`/L2) | validation | 94.29% | 0.9292 | 0.9205 | 0.8353 |
| Jaccard (`MinHashLSH`) | validation | 95.54% | 0.9443 | 0.9368 | 0.6391 |
| Cosine (`BRPLSH`/L2) | test | 98.33% | 0.9834 | 0.9741 | 0.7179 |
| Jaccard (`MinHashLSH`) | test | 88.53% | 0.8850 | 0.8555 | 0.4201 |

## Section 12: Classification Evaluation (Balanced 3,000 Unseen Test & 120 Diagnostic)
| Model | Val Acc | Val Macro F1 | Test Acc | Test Macro F1 | Direct F1 | Internet F1 | RAG F1 | OvR AUC | Diag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PySpark `MLP` (FFN+BPN) | 94.66% | 0.9337 | 96.23% | 0.9623 | 0.9442 | 0.9681 | 0.9746 | 0.9985 | 108/120 |
| PySpark `NaiveBayes` | 88.59% | 0.8782 | 89.10% | 0.8901 | 0.8485 | 0.8300 | 0.9916 | 0.9809 | 115/120 |
| `GA Bucket-Brigade` (Schema GA) | 89.34% | 0.8745 | 87.30% | 0.8684 | 0.7784 | 0.9500 | 0.8768 | N/A | 109/120 |
| PySpark `RandomForest` | 94.54% | 0.9344 | 86.40% | 0.8641 | 0.8259 | 0.8145 | 0.9518 | 0.9960 | 104/120 |
| PySpark `DecisionTree` | 93.57% | 0.9250 | 84.97% | 0.8507 | 0.7964 | 0.8439 | 0.9119 | 0.8608 | 101/120 |
| Mid-Sem `LinearSVC` (TF-IDF) | 97.24% | 0.9660 | 93.60% | 0.9355 | 0.9120 | 1.0000 | 0.8944 | N/A | - |
| Mid-Sem `LogisticRegression` (TF-IDF) | 97.14% | 0.9644 | 93.10% | 0.9308 | 0.9054 | 0.9945 | 0.8924 | N/A | - |
| Mid-Sem `ComplementNB` (TF-IDF) | 94.73% | 0.9376 | 92.87% | 0.9286 | 0.8918 | 0.9496 | 0.9443 | N/A | - |

## Section 13: Verification & Prediction Explanations
- Total PySpark `3.5.3` runtime: **367.069s** (`artifacts/endsem/evaluation/pyspark_run.log`).
- Screenshots: [spark_execution_screenshot.png](file:///home/arpit/query-route-mining/artifacts/endsem/evaluation/spark_execution_screenshot.png), [prediction_explanations_screenshot.png](file:///home/arpit/query-route-mining/artifacts/endsem/evaluation/prediction_explanations_screenshot.png)

### Case 1: `endsem-test-direct-tatqa-0001` (`test`, true `direct`)
- **Models:** MLP=`direct` (direct=1.000, internet=0.000, rag=0.000), RF=`direct`, DT=`direct`, GA=`rag`
- **Rationale:** Although the TAT-QA prompt-context wrapper retains the header mentioning a stored financial-report excerpt, the complete table is supplied inline inside user_context. PySpark MLP (P(direct)=1.000), Random Forest (P(direct)=0.991), Decision Tree (cfi:route_hits_rag=0, cfi:route_hits_direct=14 > 4.5, struct:has_context=1), and the top cosine nearest neighbors (cos=0.961) route to direct. By contrast, GA Bucket-Brigade mispredicts rag because unpruned header bigram rules such as 'reference document' (bid=322.87) and 'document' (bid=317.10) accumulate a higher combined bid than the table indicators.

### Case 2: `endsem-test-internet-0001` (`test`, true `internet`)
- **Models:** MLP=`internet` (direct=0.000, internet=1.000, rag=0.000), RF=`internet`, DT=`internet`, GA=`internet`
- **Rationale:** With an empty user_context and a request targeting ISRO's latest public official bulletin, all four end-semester models agree on internet (MLP P(internet)=1.000, Random Forest P(internet)=0.689). The GA Bucket-Brigade fires explicit conjunctive cue rules (cue:freshness AND shape:context:empty, bid=235.49) alongside prompt:w1:public (bid=135.27), while the Decision Tree separates via cfi:route_hits_internet=6 > 0.5 and cluster:kmeans_7=1.

### Case 3: `endsem-test-rag-tatqa-0001` (`test`, true `rag`)
- **Models:** MLP=`rag` (direct=0.000, internet=0.000, rag=1.000), RF=`rag`, DT=`rag`, GA=`rag`
- **Rationale:** In this unseen TAT-QA question, user_context contains only the short 1-25 word pointer sentence with no table attached. Every model predicts rag unanimously (MLP P(rag)=1.000, Random Forest P(rag)=1.000): the Decision Tree resolves at depth 1 on cfi:route_hits_rag=3 > 0.5, the Bucket-Brigade activates shape:context_words:1-25 with cue:omission_ref, and all top-3 cosine neighbors belong to withheld TAT-QA retrieval items (cos=0.774 to 0.789).

### Case 4: `diag-doc-01-c` (`diagnostic`, true `direct`)
- **Models:** MLP=`direct` (direct=1.000, internet=0.000, rag=0.000), RF=`rag`, DT=`rag`, GA=`direct`
- **Rationale:** This controlled diagnostic flips a named document query into direct by pasting the Q4 figure inline ('Quarterly Earnings Brief: Q4 revenue grew 14.2% YoY to $4.8B'). PySpark MLP (P(direct)=1.000) and GA Bucket-Brigade correctly route to direct because cue:supplied_evidence (bid=185.99) and shape:context:present (bid=175.88) outbid the generic short-context prior shape:context_words:1-25 (bid=175.64). Conversely, both Decision Tree and Random Forest (P(rag)=0.699) misclassify rag because the root decision split triggers immediately when cfi:route_hits_rag = 1 > 0.5.

