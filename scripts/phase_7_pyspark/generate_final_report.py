"""Generate the combined Mid-Semester + End-Semester report (Markdown, HTML, and PDF)."""
import base64
import csv
import html as html_mod
import json
from pathlib import Path
import subprocess

PROJECT = Path(__file__).resolve().parents[2]
REPO_URL = "https://github.com/ArpitKrSingh7/query-route-mining"

TEAM_MEMBERS = [
    "Faraz Nezami (CS23I1031)",
    "Arpit Kumar Singh (CS23I1022)",
    "Abdur Rahim (CS23I1019)",
    "Ayush Mishra (CS23I1058)",
]


def _load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _img_b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _fmt_pct(v) -> str:
    return f"{v * 100:.2f}%" if v is not None else "N/A"


def _fmt_f1(v) -> str:
    return f"{v:.4f}" if v is not None else "N/A"


def _fmt_probs(probs: dict) -> str:
    return f"direct={probs['direct']:.3f}, internet={probs['internet']:.3f}, rag={probs['rag']:.3f}"


def _case_rationale(ex: dict) -> str:
    """Return a concise grounded explanation tying observed cues/splits to model predictions."""
    cid = ex["id"]
    p = ex["mlp_probabilities"]
    rf_p = ex.get("rf_probabilities", {})
    if cid == "endsem-test-direct-tatqa-0001":
        return (
            f"Supplied-context TAT-QA table: although the preface mentions a stored financial-report excerpt, "
            f"the full table is pasted directly in context. MLP (direct={p['direct']:.3f}), RandomForest "
            f"(direct={rf_p.get('direct', 0):.3f}), DecisionTree (cfi:route_hits_rag=0, hits_direct=14 > 4.5, has_context=1), "
            f"and top Cosine neighbors (cos=0.961) correctly route to direct, whereas GA Bucket-Brigade misfires to rag "
            f"on unpruned context bigrams ('reference document', bid=322.87)."
        )
    if cid == "endsem-test-internet-0001":
        return (
            f"Empty user_context paired with a live-bulletin lookup ('ISRO latest official bulletin'): "
            f"all four models agree on internet (MLP internet={p['internet']:.3f}, RF internet={rf_p.get('internet', 0):.3f}). "
            f"GA triggers cue:freshness AND shape:context:empty (bid=235.49), while DecisionTree separates on "
            f"cfi:route_hits_internet=6 > 0.5 and cluster:kmeans_7=1."
        )
    if cid == "endsem-test-rag-tatqa-0001":
        return (
            f"Unseen TAT-QA query whose user_context has only the 1-25 word pointer preface without an attached table: "
            f"all models predict rag unanimously (MLP rag={p['rag']:.3f}, RF rag={rf_p.get('rag', 0):.3f}). "
            f"DecisionTree terminates at depth 1 (cfi:route_hits_rag=3 > 0.5) and GA fires cue:omission_ref AND shape:context_words:1-25."
        )
    return (
        f"Supplied-evidence boundary diagnostic: the prompt names an internal 'Quarterly Earnings Brief' excerpt, "
        f"but the $4.8B Q4 figure is pasted inline in user_context. MLP (direct={p['direct']:.3f}) and GA "
        f"(cue:supplied_evidence bid=185.99 + shape:context:present 175.88 > shape:context_words:1-25 175.64) "
        f"resolve direct, whereas DecisionTree and RandomForest (rag={rf_p.get('rag', 0):.3f}) trip on a single root hit of cfi:route_hits_rag > 0.5."
    )


def build_report(project: Path = PROJECT) -> None:
    rep_dir = project / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    train_v1_audit = _load_json(project / "data/training/v1/audit.json")
    dev_v1_audit = _load_json(project / "data/development/v1/audit.json")
    feat_v1_audit = _load_json(project / "artifacts/features/v1/audit.json")
    mining_v4_audit = _load_json(project / "artifacts/mining/v4/audit.json")
    arm_v1_sum = _load_json(project / "artifacts/arm/reports/v1/summary.json")
    text_v1_sum = _load_json(project / "artifacts/classifiers/reports/text-v1/summary.json")
    ablation_sum = _load_json(project / "artifacts/ablations/reports/v1/summary.json")
    diag_sum = _load_json(project / "artifacts/diagnostics/v1/summary.json")

    endsem_manifest = _load_json(project / "artifacts/endsem/endsem_manifest.json")
    endsem_mining = _load_json(project / "artifacts/endsem/mining/mining_summary.json")
    endsem_cluster = _load_json(project / "artifacts/endsem/clustering/clustering_similarity_summary.json")
    endsem_eval = _load_json(project / "artifacts/endsem/evaluation/endsem_evaluation_summary.json")
    test_audit = _load_json(project / "data/testing/endsem/audit.json")

    ablation_rows = list(csv.DictReader((project / "artifacts/ablations/reports/v1/comparison.csv").open(encoding="utf-8")))
    abl_by_var = {}
    for row in ablation_rows:
        abl_by_var.setdefault(row["variant"], {})[row["family"]] = float(row["macro_f1"])

    n_train = dev_v1_audit["splits"]["train"]["rows"]
    n_val = dev_v1_audit["splits"]["validation"]["rows"]
    n_test = test_audit["rows"]
    fm = endsem_manifest["feature_metadata"]
    fm = endsem_manifest["feature_metadata"]
    fp = endsem_mining["fpgrowth"]
    dic = endsem_mining["dic"]
    cm = endsem_mining["cfi_mfi"]
    cfi_m = endsem_mining["cfi_classifier"]
    cl = endsem_cluster["clustering"]
    sim_ev = endsem_cluster["similarity"]["nearest_neighbor_evaluation"]
    em = endsem_eval["endsem_models"]
    ms = endsem_eval["midsem_baseline_comparison"]

    # ==================== MARKDOWN REPORT ====================
    md = [
        "# Query Route Mining: Mid-Semester and End-Semester Project Report",
        "",
        "**Course:** CS5010 / 25CS5002 (Analytics and Systems of Big Data)  ",
        f"**Team:** {', '.join(TEAM_MEMBERS)}  ",
        f"**Repository:** [{REPO_URL}]({REPO_URL})  ",
        f"**Task:** Routing user queries to `direct`, `internet`, or `rag` from `prompt` and `user_context` alone  ",
        f"**Stack:** Python + Java SPMF + Scikit-Learn (Mid-Sem) | PySpark {endsem_manifest['spark_version']} (End-Sem)",
        "",
        "---",
        "",
        "# Part 1: Mid-Semester Version",
        "",
        "## 1.1 Problem Statement, Route Policy, and KDD Preparation",
        "Each incoming assistant request contains only `prompt` and `user_context`. Reference answers, dataset origins, and reasoning notes are kept in companion metadata files and excluded from classifier inputs:",
        "- `direct`: General conceptual questions, reasoning, coding, brainstorming, or tasks where the needed passage is already pasted in `user_context`.",
        "- `internet`: Time-sensitive facts, current entity prices/records, or public factual claims requiring external web verification.",
        "- `rag`: Questions referencing a private or named document, paper, or table whose contents are not supplied in `user_context`.",
        "",
        "### Dataset Integration and Leakage-Free Grouped Splitting",
        f"- **Data sources:** 7 sources (`Dolly-15k`, `FreshQA`, `QASPER`, `TAT-QA`, `CRAG`, `FRAMES`, and `1,500` synthetic multi-domain scenarios) were cleaned and merged into **{train_v1_audit['rows']:,} training-pool records** across **{train_v1_audit['grouping']['groups']:,} dependency groups** (`direct`: {train_v1_audit['route_counts']['direct']:,}, `internet`: {train_v1_audit['route_counts']['internet']:,}, `rag`: {train_v1_audit['route_counts']['rag']:,}; including {train_v1_audit['supplied_evidence_controls']} supplied-evidence controls).",
        f"- **Reproducibility note:** Local-only Phase 3 review ledgers excluded from Git were reconstructed deterministically under the documented routing policy (`scripts/phase_3/reconstruct_local_inputs.py`), and all Mid-Sem phases (4-6) were executed and verified end-to-end.",
        f"- **Grouped split (`scripts/phase_4/split_training_v1.py`):** **{n_train:,} training rows** ({dev_v1_audit['splits']['train']['groups']:,} groups) and **{n_val:,} validation rows** ({dev_v1_audit['splits']['validation']['groups']:,} groups, {dev_v1_audit['validation_actual']*100:.2f}%). Shared papers/contexts, identical normalized prompts, and prompt trigram Jaccard >= 0.85 pairs stay in the same split.",
        f"- **Training-fitted features (`scripts/phase_4/prepare_features.py`):** **{feat_v1_audit['splits']['train']['tfidf']['shape'][1]:,} TF-IDF columns** (word 1-2 grams and char_wb 3-5 grams across both fields) and **{feat_v1_audit['transaction_items']:,} discrete transaction items** (lexical items with min_df=25 plus `shape:*` length bins).",
        "",
        "## 1.2 Frequent Itemset Mining Benchmark (SPMF)",
        "Three exact FIM algorithms (`LCMFreq`, `FPGrowth_itemsets`, `Eclat`) were benchmarked on the 24,379 training transactions at support counts `250, 100, 50, 25` (max length 3, 3 repetitions, 120s timeout per run):",
        "",
        "| Support Count | Algorithm | Patterns | Median Time (s) | Median Peak RSS (MiB) | Status |",
        "|---:|---|---:|---:|---:|---|",
    ]
    for row in mining_v4_audit["summary"]:
        rss = f"{row['median_peak_rss_bytes'] / (1024**2):.1f}" if row.get("median_peak_rss_bytes") else "N/A"
        wt = f"{row['median_wall_seconds']:.3f}" if row.get("median_wall_seconds") is not None else "Timeout (120s)"
        pats = f"{row['patterns']:,}" if row.get("patterns") is not None else "-"
        st = "Complete (3/3)" if row.get("complete_repetitions") == 3 else f"Timeout ({row.get('complete_repetitions', 0)}/3)"
        md.append(f"| {row['support_count']} | {row['algorithm']} | {pats} | {wt} | {rss} | {st} |")

    md.extend([
        "",
        "`FPGrowth_itemsets` completed all thresholds fastest (1.58s at s=250 to 22.51s at s=25) with lower peak RSS than `Eclat` (188.5 MiB vs. 310.7 MiB at s=25), while `LCMFreq` timed out at s=50 and s=25.",
        "",
        "## 1.3 CBA-Inspired Class Association Rules and Text Baselines",
        "| Mid-Sem Model | Val Acc | Val Macro F1 | Direct F1 | Internet F1 | RAG F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for fam in ("LinearSVC", "LogisticRegression", "ComplementNB"):
        v = text_v1_sum["selected"][fam]["validation"]
        pr = v["per_route"]
        md.append(f"| {fam} (`{text_v1_sum['selected'][fam]['id']}`) | {_fmt_pct(v['accuracy'])} | {_fmt_f1(v['macro_f1'])} | {_fmt_f1(pr['direct']['f1-score'])} | {_fmt_f1(pr['internet']['f1-score'])} | {_fmt_f1(pr['rag']['f1-score'])} |")
    av = arm_v1_sum["validation"]
    apr = av["per_route"]
    md.append(f"| ARM Rules (`{arm_v1_sum['selected_setting']}`, {arm_v1_sum['rules']:,} rules) | {_fmt_pct(av['accuracy'])} | {_fmt_f1(av['macro_f1'])} | {_fmt_f1(apr['direct']['f1-score'])} | {_fmt_f1(apr['internet']['f1-score'])} | {_fmt_f1(apr['rag']['f1-score'])} |")
    mv = text_v1_sum["majority_validation"]
    md.append(f"| Majority Baseline (`direct`) | {_fmt_pct(mv['accuracy'])} | {_fmt_f1(mv['macro_f1'])} | {_fmt_f1(mv['per_route']['direct']['f1-score'])} | 0.0000 | 0.0000 |")

    lv = ablation_sum["leader_validation"]
    cnb_gain = abl_by_var["text-both5000"]["ComplementNB"] - abl_by_var["text-only"]["ComplementNB"]
    svc_gain = abl_by_var["text-fim5000"]["LinearSVC"] - abl_by_var["text-only"]["LinearSVC"]
    md.extend([
        "",
        "## 1.4 Mined-Feature Ablations and Routing Diagnostic",
        f"Across 162 candidate fits (9 auxiliary feature banks x 3 families x 6 hyperparameters), `{ablation_sum['leader_family']}` with `{ablation_sum['leader_variant']}` led validation at Macro F1 **{_fmt_f1(lv['macro_f1'])}** (Accuracy **{_fmt_pct(lv['accuracy'])}**). Adding mined patterns improved `ComplementNB` (+{cnb_gain:.4f} Macro F1 on `text-both5000`) while `LinearSVC` gained +{svc_gain:.4f}.",
        "",
        "| Feature Variant | LinearSVC Macro F1 | LogisticRegression Macro F1 | ComplementNB Macro F1 |",
        "|---|---:|---:|---:|",
    ])
    for var in ["text-only", "text-shape", "text-items", "text-fim1000", "text-fim5000", "text-arm", "text-both1000", "text-both5000", "text-items-fim1000", "text-items-fim5000"]:
        if var in abl_by_var:
            d = abl_by_var[var]
            md.append(f"| `{var}` | {d.get('LinearSVC', 0):.4f} | {d.get('LogisticRegression', 0):.4f} | {d.get('ComplementNB', 0):.4f} |")

    md.extend([
        "",
        "On the 120-example routing diagnostic suite (`scripts/phase_6/check_routing.py`, 30 query families testing paraphrases, supplied-evidence flips, and keyword traps):",
        "",
        "| Mid-Sem Router | Correct (/120) | Accuracy | Complete Families (/30) | Same-Route Pairs | Changed-Route Pairs |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for mname, ds in diag_sum.items():
        md.append(f"| `{mname}` | {round(ds['accuracy']*120)}/120 | {_fmt_pct(ds['accuracy'])} | {ds['complete_families']}/30 | {ds['same']['both_correct']}/{ds['same']['pairs']} | {ds['change']['both_correct']}/{ds['change']['pairs']} |")
    md.extend([
        "",
        "- **Diagnostic finding:** `svm_text` and `text-shape` led at **98/120 (81.67%)** and handled **37/55** changed-route boundary flips, whereas injecting unpruned `text-fim1000` items lowered accuracy to **91/120** (same-route consistency dropped from **31/35** to **25/35**) and standalone `arm` rules solved only **8/30** full families.",
    ])

    # ==================== END-SEMESTER VERSION ====================
    md.extend([
        "",
        "---",
        "",
        "# Part 2: End-Semester Version (Post-Midsem Topics in PySpark)",
        "",
        "## 2.1 Post-Midsem Coverage and New Algorithms per Task",
        f"All post-midsem tasks are implemented in **PySpark {endsem_manifest['spark_version']}** (`scripts/phase_7_pyspark/`), using a new algorithm for every data mining task compared to the mid-semester version:",
        "",
        "| Data Mining Task | Mid-Sem Algorithm | New End-Sem Algorithm (PySpark) | Syllabus Mapping |",
        "|---|---|---|---|",
        "| Pattern Mining | SPMF FP-Growth, Eclat, LCMFreq; CBA ARM | PySpark `FPGrowth`, Spark RDD Dynamic Itemset Counting (DIC), Spark A-Close (CFI) & Pincer-Search (MFI) + CFI Rules | Lectures 8-12 |",
        "| Clustering | None | PySpark `KMeans` (k=3, 8), PySpark `BisectingKMeans` (Hierarchical Divisive), Spark RDD `DBSCAN` | Lectures 20-21 & DBSCAN |",
        "| Similarity Measures | None | Cosine (`BucketedRandomProjectionLSH` / L2) & Jaccard (`MinHashLSH`) 5-NN retrieval | Lecture 22 |",
        "| Classification | Sklearn LinearSVC, LogisticRegression, ComplementNB | PySpark `DecisionTreeClassifier`, `RandomForestClassifier`, `NaiveBayes`, `MultilayerPerceptronClassifier` (FFN+BPN), Schema GA + Bucket-Brigade | Lectures 13-19 |",
        "",
        "## 2.2 Distributed Feature Pipeline and Pattern Mining (FP-Growth, DIC, CFI, MFI)",
        f"- **DataFrames & Features:** `train` ({n_train:,} rows), `validation` ({n_val:,} rows), balanced unseen `endsem test` ({n_test:,} rows: 1,000 per route from unseen TAT-QA contexts and disjoint multi-domain queries with zero exact or trigram Jaccard >= 0.85 overlap against dev), and `diagnostic` (120 rows). Fitted strictly on train: `CountVectorizer` (`{fm['total_tree_nb_features']:,}` tree features), L2-normalized TF-IDF + binary structural cues for `NaiveBayes`, `HashingTF` + `IDF` + `Normalizer` + `PCA(k={fm['pca_dim']})` + `StandardScaler` (`{fm['dense_features_dim']}` dense features), and inverse-frequency `class_weight` via `weightCol`.",
        f"- **PySpark `FPGrowth` & Spark RDD DIC (Lecture 8):** At `minSupport={fp['min_support_fraction']}` (min support count `{dic['min_support_count']}`, max length 3, 36 stopwords filtered), PySpark `FPGrowth` mined **{fp['total_frequent_itemsets_len_le_3']:,}** itemsets in **{fp['unlabeled_wall_seconds']}s** (**{fp['spark_route_rules_extracted']:,}** class rules); 4-partition Spark RDD DIC mined **{dic['total_frequent_patterns']:,}** patterns in **{dic['wall_seconds']}s** (`exact_match_with_fpgrowth = {dic['exact_match_with_fpgrowth']}`).",
        f"- **Closed & Maximal Frequent Itemsets (A-Close & Pincer-Search):** Compressed **{cm['total_frequent']:,}** frequent itemsets to **{cm['cfi_count']:,} CFI** (**{cm['cfi_compression_ratio']}x** lossless compression) and **{cm['mfi_count']:,} MFI** (**{cm['mfi_compression_ratio']}x** compression). Ordered non-redundant CFI rules ({cfi_m['num_rules']} rules, fallback `{cfi_m['fallback_route']}`) scored Validation Macro F1 **{_fmt_f1(cfi_m['metrics']['validation']['macro_f1'])}** and Test Macro F1 **{_fmt_f1(cfi_m['metrics']['test']['macro_f1'])}** (coverage {_fmt_pct(cfi_m['metrics']['test']['rule_coverage'])}).",
        "",
        "| DIC Step | Partition | Rows | Promoted DC->DS | Finalized SS | Pruned SC | Active DC | Active DS | Cumulative SS |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for tr in dic["checkpoint_trace"]:
        md.append(f"| {tr['step']} | P{tr['partition']} | {tr['partition_rows']:,} | {tr['newly_promoted_to_DS']} | {tr['newly_finalized_SS']} | {tr['pruned_SC']} | {tr['active_DC']} | {tr['active_DS']} | {tr['total_SS']} |")

    db = cl["dbscan"]
    md.extend([
        "",
        "## 2.3 Clustering and Similarity Measures in PySpark",
        "| Algorithm | Clusters | Cosine Silhouette | WSSSE | Purity vs Route | NMI vs Route | Notes |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for cname, lbl in [
        ("kmeans_k3", "PySpark `KMeans` (k=3)"),
        ("kmeans_k8", "PySpark `KMeans` (k=8)"),
        ("bisecting_kmeans_k3", "PySpark `BisectingKMeans` (k=3, Hierarchical)"),
        ("bisecting_kmeans_k8", "PySpark `BisectingKMeans` (k=8, Hierarchical)"),
    ]:
        c = cl[cname]
        md.append(f"| {lbl} | {c['k']} | {c['silhouette_cosine']:.4f} | {c['wssse_training_cost']:.1f} | {c['train_purity_vs_route']:.4f} | {c['train_nmi_vs_route']:.4f} | ARI={c['train_ari_vs_route']:.4f} |")
    md.append(f"| Spark RDD `DBSCAN` (eps={db['eps']}, minPts={db['min_pts']}) | {db['clusters_found']} (+noise) | {db['silhouette_cosine_non_noise']:.4f} | N/A | {db['purity_non_noise_vs_route']:.4f} | {db['nmi_all_vs_route']:.4f} | Core={db['core_points']:,}, Border={db['border_points']:,}, Noise={db['noise_points']:,} ({db['noise_fraction']*100:.1f}%) |")
    md.extend([
        "",
        f"Running clustering on the L2-normalized 80D PCA subspace (`pca_l2`) prevents shared empty-context structural padding from merging unrelated queries. `KMeans` (k=8) reaches Cosine Silhouette **0.2727** and route Purity **0.8864**, while `DBSCAN` (`eps={db['eps']}`) isolates dense `rag` paper/financial cores (`QASPER` and `TAT-QA`) with positive non-noise Cosine Silhouette **{db['silhouette_cosine_non_noise']:.4f}** and assigns ambiguous/sparse queries to noise ({db['noise_fraction']*100:.1f}%).",
        "",
        f"![PySpark Clustering Comparison](file://{(project / 'artifacts/endsem/clustering/clusters_comparison.png').as_posix()})",
        "",
        "| Similarity Measure | Split | 5-NN Accuracy | 5-NN Macro F1 | Neighbor Agreement | Mean Top-1 Sim |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for sp in ("validation", "test"):
        for skey, slbl in (("cosine_5nn", "Cosine (`BRPLSH` / Dense L2)"), ("jaccard_5nn", "Jaccard (`MinHashLSH` / Items)")):
            s = sim_ev[sp][skey]
            sv = s.get("mean_top1_cosine_sim", s.get("mean_top1_jaccard_sim"))
            md.append(f"| {slbl} | {sp} | {_fmt_pct(s['accuracy'])} | {_fmt_f1(s['macro_f1'])} | {s['mean_neighbor_label_agreement']:.4f} | {sv:.4f} |")

    md.extend([
        "",
        "## 2.4 Predictive Modeling and Unified Evaluation Metrics",
        "| Model | Val Acc | Val Macro F1 | Test Acc (3k) | Test Macro F1 | Direct F1 | Internet F1 | RAG F1 | OvR AUC | Diag (/120) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for title, rec in [
        ("PySpark `MLP` (FFN+BPN)", em["MLP_FFN_BPN_PySpark"]),
        ("PySpark `NaiveBayes`", em["NaiveBayes_PySpark"]),
        ("PySpark `RandomForest`", em["RandomForest_PySpark"]),
        ("PySpark `DecisionTree`", em["DecisionTree_PySpark"]),
        ("`GA Bucket-Brigade` (Schema GA)", em["GA_BucketBrigade"]),
    ]:
        m = rec["metrics"]
        vm, tm, dm = m["validation"], m["test"], m["diagnostic"]
        pr = tm["per_route"]
        auc = f"{tm['ovr_roc_auc']:.4f}" if tm.get("ovr_roc_auc") is not None else "N/A"
        md.append(f"| {title} | {_fmt_pct(vm['accuracy'])} | {_fmt_f1(vm['macro_f1'])} | {_fmt_pct(tm['accuracy'])} | {_fmt_f1(tm['macro_f1'])} | {_fmt_f1(pr['direct']['f1'])} | {_fmt_f1(pr['internet']['f1'])} | {_fmt_f1(pr['rag']['f1'])} | {auc} | {round(dm['accuracy']*120)}/120 |")
    for mkey, mlbl in [
        ("MidSem_LinearSVC", "Mid-Sem `LinearSVC` (TF-IDF)"),
        ("MidSem_LogisticRegression", "Mid-Sem `LogisticRegression` (TF-IDF)"),
        ("MidSem_ComplementNB", "Mid-Sem `ComplementNB` (TF-IDF)"),
    ]:
        vm, tm = ms[mkey]["validation"], ms[mkey]["test"]
        pr = tm["per_route"]
        md.append(f"| {mlbl} | {_fmt_pct(vm['accuracy'])} | {_fmt_f1(vm['macro_f1'])} | {_fmt_pct(tm['accuracy'])} | {_fmt_f1(tm['macro_f1'])} | {_fmt_f1(pr['direct']['f1'])} | {_fmt_f1(pr['internet']['f1'])} | {_fmt_f1(pr['rag']['f1'])} | N/A | - |")

    mlp_tm = em["MLP_FFN_BPN_PySpark"]["metrics"]["test"]
    mlp_dm = em["MLP_FFN_BPN_PySpark"]["metrics"]["diagnostic"]
    nb_tm = em["NaiveBayes_PySpark"]["metrics"]["test"]
    nb_dm = em["NaiveBayes_PySpark"]["metrics"]["diagnostic"]
    rf_tm = em["RandomForest_PySpark"]["metrics"]["test"]
    dt_tm = em["DecisionTree_PySpark"]["metrics"]["test"]
    svc_tm = ms["MidSem_LinearSVC"]["test"]
    md.extend([
        "",
        "Key findings from final evaluation:",
        f"- **PySpark `MLP` (FFN+BPN)** on standardized dense PCA+structural features leads all parametric classifiers on the unseen 3,000-row balanced test set (**{mlp_tm['macro_f1']:.4f}** Macro F1 vs. Mid-Sem LinearSVC **{svc_tm['macro_f1']:.4f}**) and scores **{round(mlp_dm['accuracy']*120)}/120 ({mlp_dm['accuracy']*100:.2f}%)** on the 120-case diagnostic suite.",
        f"- **PySpark `NaiveBayes`** achieves **{nb_tm['macro_f1']:.4f}** Test Macro F1 (OvR AUC **{nb_tm['ovr_roc_auc']:.4f}**, Diagnostic **{round(nb_dm['accuracy']*120)}/120**) using L2-normalized TF-IDF and binary structural indicators instead of raw character counts.",
        f"- **Balanced `weightCol` in Trees:** Inverse-frequency class weights enable PySpark `DecisionTree` (**{dt_tm['macro_f1']:.4f}** Test Macro F1) and `RandomForest` (**{rf_tm['macro_f1']:.4f}** Test Macro F1, OvR AUC **{rf_tm['ovr_roc_auc']:.4f}**) to retain minority-class recall on balanced test data.",
        "",
        f"![Model Comparison](file://{(project / 'artifacts/endsem/evaluation/model_comparison.png').as_posix()})",
        "",
        f"![Confusion Matrices](file://{(project / 'artifacts/endsem/evaluation/confusion_matrices.png').as_posix()})",
        "",
        f"![GA Bucket-Brigade Fitness](file://{(project / 'artifacts/endsem/evaluation/ga_fitness_curve.png').as_posix()})",
        "",
        "## 2.5 PySpark Execution Log and Pipeline Verification",
        f"Pipeline completed end-to-end in PySpark {endsem_manifest['spark_version']} (`total_wall_seconds = {endsem_manifest['total_wall_seconds']}s`; code at [`scripts/phase_7_pyspark/`]({REPO_URL}/tree/main/scripts/phase_7_pyspark)).",
        "",
        f"![PySpark Execution Output Screenshot](file://{(project / 'artifacts/endsem/evaluation/spark_execution_screenshot.png').as_posix()})",
        "",
        "## 2.6 Concrete Model Prediction Explanations and Rationale",
        f"![Model Prediction Explanations Screenshot](file://{(project / 'artifacts/endsem/evaluation/prediction_explanations_screenshot.png').as_posix()})",
        "",
    ])
    for idx, ex in enumerate(endsem_eval["prediction_explanations"], 1):
        path_str = " -> ".join(s["condition"] if "condition" in s else f"LEAF({s['leaf_prediction']})" for s in ex["decision_tree_path"])
        ga_str = "; ".join(f"`{g['rule']}` -> {g['route']} (bid={g['bid_weight']})" for g in ex["top_matched_ga_rules"][:3]) or "Fallback majority"
        nbr_str = "; ".join(f"`{n['train_id']}` ({n['train_route']}, cos={n['cosine_similarity']:.3f})" for n in ex["top3_cosine_neighbors"])
        md.extend([
            f"### Case {idx}: `{ex['id']}` (`{ex['split']}`, True Route: `{ex['true_route']}`)",
            f"- **Prompt:** {ex['prompt']}",
            f"- **Context Preview:** `{ex['user_context_preview']}`",
            f"- **Model Outputs:** MLP=`{ex['predictions']['MLP_FFN_BPN']}` ({_fmt_probs(ex['mlp_probabilities'])}), RandomForest=`{ex['predictions']['RandomForest']}`, DecisionTree=`{ex['predictions']['DecisionTree']}`, GA Bucket-Brigade=`{ex['predictions']['GA_BucketBrigade']}`.",
            f"- **Decision Tree Trace:** `{path_str}`",
            f"- **GA Active Rules:** {ga_str}",
            f"- **Top-3 Cosine Neighbors:** {nbr_str}",
            f"- **Prediction Rationale:** {_case_rationale(ex)}",
            "",
        ])

    md_path = rep_dir / "Query_Route_Mining_Final_Report.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    html_body = _build_html_report(
        project, train_v1_audit, dev_v1_audit, feat_v1_audit,
        mining_v4_audit, arm_v1_sum, text_v1_sum, ablation_sum, abl_by_var, diag_sum,
        endsem_manifest, endsem_mining, endsem_cluster, endsem_eval, test_audit,
    )
    html_path = rep_dir / "Query_Route_Mining_Final_Report.html"
    pdf_path = rep_dir / "Query_Route_Mining_Final_Report.pdf"
    html_path.write_text(html_body, encoding="utf-8")

    subprocess.run(
        ["google-chrome", "--headless", "--disable-gpu", "--no-sandbox",
         f"--print-to-pdf={pdf_path}", "--no-pdf-header-footer", html_path.as_uri()],
        check=True, capture_output=True, text=True, timeout=60,
    )
    print(f"Generated reports:\n  - {md_path}\n  - {html_path}\n  - {pdf_path}")


def _build_html_report(
    project, train_v1_audit, dev_v1_audit, feat_v1_audit,
    mining_v4_audit, arm_v1_sum, text_v1_sum, ablation_sum, abl_by_var, diag_sum,
    endsem_manifest, endsem_mining, endsem_cluster, endsem_eval, test_audit,
) -> str:
    imgs = {
        "cluster": _img_b64(project / "artifacts/endsem/clustering/clusters_comparison.png"),
        "compare": _img_b64(project / "artifacts/endsem/evaluation/model_comparison.png"),
        "cm": _img_b64(project / "artifacts/endsem/evaluation/confusion_matrices.png"),
        "ga": _img_b64(project / "artifacts/endsem/evaluation/ga_fitness_curve.png"),
        "term": _img_b64(project / "artifacts/endsem/evaluation/spark_execution_screenshot.png"),
        "explain": _img_b64(project / "artifacts/endsem/evaluation/prediction_explanations_screenshot.png"),
    }

    spmf_rows = ""
    for r in mining_v4_audit["summary"]:
        rss = f"{r['median_peak_rss_bytes']/(1024**2):.1f}" if r.get("median_peak_rss_bytes") else "N/A"
        wt = f"{r['median_wall_seconds']:.3f}s" if r.get("median_wall_seconds") is not None else "Timeout (120s)"
        pats = f"{r['patterns']:,}" if r.get("patterns") is not None else "-"
        st = "Complete (3/3)" if r.get("complete_repetitions") == 3 else f"Timeout ({r.get('complete_repetitions', 0)}/3)"
        spmf_rows += f"<tr><td>{r['support_count']}</td><td>{r['algorithm']}</td><td>{pats}</td><td>{wt}</td><td>{rss}</td><td>{st}</td></tr>"

    mid_cls_rows = ""
    for fam in ("LinearSVC", "LogisticRegression", "ComplementNB"):
        v = text_v1_sum["selected"][fam]["validation"]
        pr = v["per_route"]
        mid_cls_rows += f"<tr><td>{fam} (<code>{text_v1_sum['selected'][fam]['id']}</code>)</td><td>{_fmt_pct(v['accuracy'])}</td><td>{_fmt_f1(v['macro_f1'])}</td><td>{_fmt_f1(pr['direct']['f1-score'])}</td><td>{_fmt_f1(pr['internet']['f1-score'])}</td><td>{_fmt_f1(pr['rag']['f1-score'])}</td></tr>"
    av = arm_v1_sum["validation"]
    apr = av["per_route"]
    mid_cls_rows += f"<tr><td>ARM Rules (<code>{arm_v1_sum['selected_setting']}</code>, {arm_v1_sum['rules']:,} rules)</td><td>{_fmt_pct(av['accuracy'])}</td><td>{_fmt_f1(av['macro_f1'])}</td><td>{_fmt_f1(apr['direct']['f1-score'])}</td><td>{_fmt_f1(apr['internet']['f1-score'])}</td><td>{_fmt_f1(apr['rag']['f1-score'])}</td></tr>"
    mv = text_v1_sum["majority_validation"]
    mid_cls_rows += f"<tr><td>Majority Baseline (<code>direct</code>)</td><td>{_fmt_pct(mv['accuracy'])}</td><td>{_fmt_f1(mv['macro_f1'])}</td><td>{_fmt_f1(mv['per_route']['direct']['f1-score'])}</td><td>0.0000</td><td>0.0000</td></tr>"

    abl_tbl_rows = ""
    for var in ["text-only", "text-shape", "text-items", "text-fim1000", "text-fim5000", "text-arm", "text-both1000", "text-both5000", "text-items-fim1000", "text-items-fim5000"]:
        if var in abl_by_var:
            d = abl_by_var[var]
            abl_tbl_rows += f"<tr><td><code>{var}</code></td><td>{d.get('LinearSVC', 0):.4f}</td><td>{d.get('LogisticRegression', 0):.4f}</td><td>{d.get('ComplementNB', 0):.4f}</td></tr>"

    diag_rows_html = ""
    for mn, ds in diag_sum.items():
        diag_rows_html += f"<tr><td><code>{mn}</code></td><td>{round(ds['accuracy']*120)}/120 ({_fmt_pct(ds['accuracy'])})</td><td>{ds['complete_families']}/30</td><td>{ds['same']['both_correct']}/{ds['same']['pairs']}</td><td>{ds['change']['both_correct']}/{ds['change']['pairs']}</td></tr>"

    dic = endsem_mining["dic"]
    dic_rows_html = "".join(
        f"<tr><td>{t['step']}</td><td>P{t['partition']}</td><td>{t['partition_rows']:,}</td><td>{t['newly_promoted_to_DS']}</td><td>{t['newly_finalized_SS']}</td><td>{t['pruned_SC']}</td><td>{t['active_DC']}</td><td>{t['active_DS']}</td><td>{t['total_SS']}</td></tr>"
        for t in dic["checkpoint_trace"]
    )

    cl = endsem_cluster["clustering"]
    cl_rows_html = ""
    for k, lbl in [
        ("kmeans_k3", "PySpark KMeans (k=3)"),
        ("kmeans_k8", "PySpark KMeans (k=8)"),
        ("bisecting_kmeans_k3", "PySpark BisectingKMeans (k=3, Hierarchical)"),
        ("bisecting_kmeans_k8", "PySpark BisectingKMeans (k=8, Hierarchical)"),
    ]:
        c = cl[k]
        cl_rows_html += f"<tr><td>{lbl}</td><td>{c['k']}</td><td>{c['silhouette_cosine']:.4f}</td><td>{c['wssse_training_cost']:.1f}</td><td>{c['train_purity_vs_route']:.4f}</td><td>{c['train_nmi_vs_route']:.4f}</td><td>ARI={c['train_ari_vs_route']:.4f}</td></tr>"
    db = cl["dbscan"]
    cl_rows_html += f"<tr><td>Spark RDD DBSCAN (eps={db['eps']}, minPts={db['min_pts']})</td><td>{db['clusters_found']} (+noise)</td><td>{db['silhouette_cosine_non_noise']:.4f}</td><td>-</td><td>{db['purity_non_noise_vs_route']:.4f}</td><td>{db['nmi_all_vs_route']:.4f}</td><td>Noise={db['noise_points']:,} ({db['noise_fraction']*100:.1f}%)</td></tr>"

    sim_ev = endsem_cluster["similarity"]["nearest_neighbor_evaluation"]
    sim_rows_html = ""
    for sp in ("validation", "test"):
        for sk, sl in (("cosine_5nn", "Cosine 5-NN (BRPLSH / L2)"), ("jaccard_5nn", "Jaccard 5-NN (MinHashLSH)")):
            s = sim_ev[sp][sk]
            sv = s.get("mean_top1_cosine_sim", s.get("mean_top1_jaccard_sim"))
            sim_rows_html += f"<tr><td>{sl}</td><td>{sp}</td><td>{_fmt_pct(s['accuracy'])}</td><td>{_fmt_f1(s['macro_f1'])}</td><td>{s['mean_neighbor_label_agreement']:.4f}</td><td>{sv:.4f}</td></tr>"

    em = endsem_eval["endsem_models"]
    ms = endsem_eval["midsem_baseline_comparison"]
    eval_rows_html = ""
    for title, rec in [
        ("PySpark MLP (FFN+BPN)", em["MLP_FFN_BPN_PySpark"]),
        ("PySpark Naive Bayes", em["NaiveBayes_PySpark"]),
        ("PySpark Random Forest", em["RandomForest_PySpark"]),
        ("PySpark Decision Tree", em["DecisionTree_PySpark"]),
        ("GA Bucket-Brigade (Schema GA)", em["GA_BucketBrigade"]),
    ]:
        m = rec["metrics"]
        vm, tm, dm = m["validation"], m["test"], m["diagnostic"]
        pr = tm["per_route"]
        auc = f"{tm['ovr_roc_auc']:.4f}" if tm.get("ovr_roc_auc") is not None else "N/A"
        eval_rows_html += f"<tr><td><b>{title}</b></td><td>{_fmt_pct(vm['accuracy'])}</td><td>{_fmt_f1(vm['macro_f1'])}</td><td>{_fmt_pct(tm['accuracy'])}</td><td>{_fmt_f1(tm['macro_f1'])}</td><td>{_fmt_f1(pr['direct']['f1'])}</td><td>{_fmt_f1(pr['internet']['f1'])}</td><td>{_fmt_f1(pr['rag']['f1'])}</td><td>{auc}</td><td>{round(dm['accuracy']*120)}/120</td></tr>"
    for mkey, mlbl in [
        ("MidSem_LinearSVC", "Mid-Sem LinearSVC (TF-IDF)"),
        ("MidSem_LogisticRegression", "Mid-Sem LogisticRegression (TF-IDF)"),
        ("MidSem_ComplementNB", "Mid-Sem ComplementNB (TF-IDF)"),
    ]:
        vm, tm = ms[mkey]["validation"], ms[mkey]["test"]
        pr = tm["per_route"]
        eval_rows_html += f"<tr><td>{mlbl}</td><td>{_fmt_pct(vm['accuracy'])}</td><td>{_fmt_f1(vm['macro_f1'])}</td><td>{_fmt_pct(tm['accuracy'])}</td><td>{_fmt_f1(tm['macro_f1'])}</td><td>{_fmt_f1(pr['direct']['f1'])}</td><td>{_fmt_f1(pr['internet']['f1'])}</td><td>{_fmt_f1(pr['rag']['f1'])}</td><td>-</td><td>-</td></tr>"

    explain_cards_text = ""
    for idx, ex in enumerate(endsem_eval["prediction_explanations"], 1):
        p = ex["mlp_probabilities"]
        explain_cards_text += (
            f"<div class='exp-item'><b>Case {idx} [{ex['split'].upper()}] <code>{html_mod.escape(ex['id'])}</code> (True: <code>{ex['true_route']}</code>):</b> "
            f"MLP=<code>{ex['predictions']['MLP_FFN_BPN']}</code> ({p['direct']:.3f}/{p['internet']:.3f}/{p['rag']:.3f}), "
            f"RF=<code>{ex['predictions']['RandomForest']}</code>, DT=<code>{ex['predictions']['DecisionTree']}</code>, "
            f"GA=<code>{ex['predictions']['GA_BucketBrigade']}</code>: {html_mod.escape(_case_rationale(ex))}</div>"
        )

    fm = endsem_manifest["feature_metadata"]
    fp = endsem_mining["fpgrowth"]
    cm = endsem_mining["cfi_mfi"]
    cfi_m = endsem_mining["cfi_classifier"]
    lv = ablation_sum["leader_validation"]
    cnb_gain = abl_by_var["text-both5000"]["ComplementNB"] - abl_by_var["text-only"]["ComplementNB"]
    svc_gain = abl_by_var["text-fim5000"]["LinearSVC"] - abl_by_var["text-only"]["LinearSVC"]
    mlp_tm = em["MLP_FFN_BPN_PySpark"]["metrics"]["test"]
    mlp_dm = em["MLP_FFN_BPN_PySpark"]["metrics"]["diagnostic"]
    nb_tm = em["NaiveBayes_PySpark"]["metrics"]["test"]
    nb_dm = em["NaiveBayes_PySpark"]["metrics"]["diagnostic"]
    rf_tm = em["RandomForest_PySpark"]["metrics"]["test"]
    dt_tm = em["DecisionTree_PySpark"]["metrics"]["test"]
    svc_tm = ms["MidSem_LinearSVC"]["test"]

    return f"""<!doctype html>
<html><head><meta charset="utf-8">
<title>Query Route Mining - Project Report</title>
<style>
  @page {{ size: A4; margin: 11mm 13mm; }}
  body {{ font-family: 'Liberation Sans', Arial, sans-serif; color: #111827; line-height: 1.35; font-size: 9.2pt; margin: 0; }}
  .header {{ border-bottom: 2px solid #1e3a8a; padding-bottom: 6px; margin-bottom: 9px; }}
  h1.title {{ font-size: 16pt; color: #111827; margin: 0 0 3px 0; }}
  .meta {{ font-size: 8.8pt; color: #374151; margin: 2px 0; }}
  h1.part {{ font-size: 12.5pt; color: #1e3a8a; border-bottom: 1.5px solid #93c5fd; padding-bottom: 3px; margin-top: 10px; page-break-after: avoid; }}
  h2 {{ font-size: 10.6pt; color: #1e293b; margin: 9px 0 4px 0; page-break-after: avoid; }}
  h3 {{ font-size: 9.8pt; color: #1e293b; margin: 7px 0 3px 0; page-break-after: avoid; }}
  p, li {{ margin: 2.5px 0; orphans: 3; widows: 3; }}
  ul {{ margin: 3px 0 6px 18px; padding: 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 5px 0 8px 0; font-size: 8.4pt; page-break-inside: avoid; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 3px 5px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #f1f5f9; color: #0f172a; font-weight: 700; }}
  code {{ background: #f1f5f9; padding: 1px 3px; border-radius: 2px; font-size: 8pt; }}
  img.fig {{ max-width: 100%; border: 1px solid #cbd5e1; margin: 5px 0 8px 0; display: block; page-break-inside: avoid; }}
  .pb {{ page-break-before: always; }}
  .exp-item {{ margin-bottom: 5px; padding-bottom: 4px; border-bottom: 1px solid #e2e8f0; page-break-inside: avoid; font-size: 8.4pt; line-height: 1.32; }}
</style>
</head><body>
<div class="header">
  <h1 class="title">Query Route Mining: Mid-Semester and End-Semester Project Report</h1>
  <div class="meta"><b>Course:</b> CS5010 / 25CS5002 (Analytics and Systems of Big Data)</div>
  <div class="meta"><b>Team Members:</b> {', '.join(TEAM_MEMBERS)}</div>
  <div class="meta"><b>Repository:</b> <a href="{REPO_URL}" style="color:#1d4ed8;text-decoration:none;">{REPO_URL}</a></div>
  <div class="meta"><b>Problem:</b> Routing assistant requests to <code>direct</code>, <code>internet</code>, or <code>rag</code> from <code>prompt</code> and <code>user_context</code> alone.</div>
</div>

<h1 class="part">Part 1: Mid-Semester Version</h1>

<h2>1.1 Problem Scope, Route Policy, and KDD Preparation</h2>
<ul>
  <li><b>Route Taxonomy:</b> <code>direct</code> (conceptual knowledge, coding, drafting, or passage-supplied tasks), <code>internet</code> (live or public-record verification), and <code>rag</code> (queries targeting named or private documents not pasted in <code>user_context</code>).</li>
  <li><b>Dataset Integration:</b> 7 sources (Dolly-15k, FreshQA, QASPER, TAT-QA, CRAG, FRAMES, plus 1,500 synthetic multi-domain scenarios) yield <b>{train_v1_audit['rows']:,}</b> training-pool rows across <b>{train_v1_audit['grouping']['groups']:,}</b> dependency groups (<code>direct</code>: {train_v1_audit['route_counts']['direct']:,}, <code>internet</code>: {train_v1_audit['route_counts']['internet']:,}, <code>rag</code>: {train_v1_audit['route_counts']['rag']:,}). Local gitignored Phase 3 review files were deterministically reconstructed under the documented routing policy (<code>reconstruct_local_inputs.py</code>).</li>
  <li><b>Grouped Split &amp; Features:</b> <b>{dev_v1_audit['splits']['train']['rows']:,}</b> train rows and <b>{dev_v1_audit['splits']['validation']['rows']:,}</b> validation rows ({dev_v1_audit['validation_actual']*100:.2f}%), keeping identical prompts, source contexts, and trigram Jaccard &ge; 0.85 pairs together; <b>{feat_v1_audit['splits']['train']['tfidf']['shape'][1]:,}</b> TF-IDF features and <b>{feat_v1_audit['transaction_items']:,}</b> transaction items fitted on train only.</li>
</ul>

<h2>1.2 Mid-Semester Frequent Pattern Mining Benchmark (SPMF)</h2>
<table>
  <tr><th>Support</th><th>Algorithm</th><th>Patterns</th><th>Median Time</th><th>Median Peak RSS (MiB)</th><th>Status</th></tr>
  {spmf_rows}
</table>

<h2>1.3 Class Association Rules, Text Baselines, and Mined-Feature Ablations</h2>
<table>
  <tr><th>Model (Mid-Semester)</th><th>Val Acc</th><th>Val Macro F1</th><th>Direct F1</th><th>Internet F1</th><th>RAG F1</th></tr>
  {mid_cls_rows}
</table>
<p>Across 162 ablation fits (9 auxiliary feature banks), <b>{ablation_sum['leader_family']} / {ablation_sum['leader_variant']}</b> reached validation Macro F1 <b>{lv['macro_f1']:.4f}</b> ({lv['accuracy']*100:.2f}%). Adding mined features improved ComplementNB (+{cnb_gain:.4f} F1 on <code>text-both5000</code>), while LinearSVC gained +{svc_gain:.4f}.</p>
<table>
  <tr><th>Ablation Feature Variant</th><th>LinearSVC Macro F1</th><th>LogisticRegression Macro F1</th><th>ComplementNB Macro F1</th></tr>
  {abl_tbl_rows}
</table>

<h2>1.4 Routing Behavior Diagnostic (120 Paired Boundary Cases)</h2>
<table>
  <tr><th>Mid-Sem Router</th><th>Correct (Accuracy)</th><th>Complete Families</th><th>Same-Route Pairs</th><th>Changed-Route Pairs</th></tr>
  {diag_rows_html}
</table>
<p><b>Diagnostic Finding:</b> <code>svm_text</code> and <code>text-shape</code> led at <b>98/120 (81.67%)</b> with <b>37/55</b> changed-route boundary flips, whereas adding unpruned FIM indicators (<code>text-fim1000</code>) lowered accuracy to <b>91/120</b> by hurting same-route consistency (31/35 &rarr; 25/35) and standalone <code>arm</code> rules solved <b>8/30</b> complete families.</p>

<div class="pb"></div>
<h1 class="part">Part 2: End-Semester Version (Post-Midsem Topics in PySpark {endsem_manifest['spark_version']})</h1>

<h2>2.1 Post-Midsem Coverage and New Algorithms per Task</h2>
<table>
  <tr><th>Data Mining Task</th><th>Mid-Sem Algorithm</th><th>New End-Sem Algorithm (PySpark)</th><th>Class Lecture</th></tr>
  <tr><td>Pattern Mining</td><td>SPMF FP-Growth, Eclat, LCMFreq; CBA ARM</td><td>PySpark <code>FPGrowth</code>, Spark RDD <b>DIC</b>, Spark <b>A-Close (CFI)</b> &amp; <b>Pincer-Search (MFI)</b> + CFI Rules</td><td>Lectures 8&ndash;12</td></tr>
  <tr><td>Clustering</td><td>None</td><td>PySpark <code>KMeans</code>, <code>BisectingKMeans</code> (Hierarchical), Spark RDD <code>DBSCAN</code></td><td>Lectures 20&ndash;21 + DBSCAN</td></tr>
  <tr><td>Similarity Measures</td><td>None</td><td>Cosine (<code>BucketedRandomProjectionLSH</code> / L2) &amp; Jaccard (<code>MinHashLSH</code>)</td><td>Lecture 22</td></tr>
  <tr><td>Classification</td><td>Sklearn LinearSVC, LogReg, ComplementNB</td><td>PySpark <code>DecisionTree</code>, <code>RandomForest</code>, <code>NaiveBayes</code>, <code>MultilayerPerceptron</code> (FFN+BPN), <b>GA Bucket-Brigade</b></td><td>Lectures 13&ndash;19</td></tr>
</table>

<h2>2.2 Distributed Feature Pipeline and Pattern Mining (FP-Growth, DIC, CFI, MFI)</h2>
<ul>
  <li><b>Feature Pipeline:</b> Spark DataFrames over <code>train</code> ({dev_v1_audit['splits']['train']['rows']:,}), <code>validation</code> ({dev_v1_audit['splits']['validation']['rows']:,}), balanced unseen <code>test</code> ({test_audit['rows']:,}: 1,000 per route), and <code>diagnostic</code> (120). Fitted on train only: <code>CountVectorizer</code> ({fm['total_tree_nb_features']:,} tree features), L2 TF-IDF + binary cues for <code>NaiveBayes</code>, <code>PCA(k={fm['pca_dim']})</code> + <code>StandardScaler</code> ({fm['dense_features_dim']} dense features), and inverse-frequency <code>class_weight</code>.</li>
  <li><b>PySpark <code>FPGrowth</code> &amp; Spark RDD DIC:</b> At <code>minSupport={fp['min_support_fraction']}</code> (count {dic['min_support_count']}), PySpark <code>FPGrowth</code> mined <b>{fp['total_frequent_itemsets_len_le_3']:,}</b> itemsets (&le;3 items) in <b>{fp['unlabeled_wall_seconds']}s</b>; 4-partition Spark RDD <b>DIC</b> mined <b>{dic['total_frequent_patterns']:,}</b> itemsets in <b>{dic['wall_seconds']}s</b> (<code>exact_match_with_fpgrowth = {dic['exact_match_with_fpgrowth']}</code>).</li>
  <li><b>CFI (A-Close) &amp; MFI (Pincer-Search):</b> Compressed {cm['total_frequent']:,} frequent itemsets to <b>{cm['cfi_count']:,} CFI</b> ({cm['cfi_compression_ratio']}x) and <b>{cm['mfi_count']:,} MFI</b> ({cm['mfi_compression_ratio']}x). Ordered CFI rules ({cfi_m['num_rules']} rules) scored Test Macro F1 <b>{cfi_m['metrics']['test']['macro_f1']:.4f}</b>.</li>
</ul>
<table>
  <tr><th>DIC Step</th><th>Partition</th><th>Rows</th><th>Promoted DC&rarr;DS</th><th>Finalized SS</th><th>Pruned SC</th><th>Active DC</th><th>Active DS</th><th>Total SS</th></tr>
  {dic_rows_html}
</table>

<h2>2.3 Clustering and Similarity Measures in PySpark</h2>
<table>
  <tr><th>Clustering Algorithm</th><th>Clusters</th><th>Cosine Silhouette</th><th>WSSSE</th><th>Purity vs Route</th><th>NMI vs Route</th><th>Notes</th></tr>
  {cl_rows_html}
</table>
<img class="fig" src="{imgs['cluster']}" alt="Clustering Comparison">
<table>
  <tr><th>Similarity Measure</th><th>Split</th><th>5-NN Accuracy</th><th>5-NN Macro F1</th><th>Neighbor Agreement</th><th>Mean Top-1 Sim</th></tr>
  {sim_rows_html}
</table>

<div class="pb"></div>
<h2>2.4 Predictive Modeling and Unified Evaluation Metrics</h2>
<p>Models were tuned strictly on validation ({dev_v1_audit['splits']['validation']['rows']:,} rows) and evaluated once on the disjoint {test_audit['rows']:,}-row balanced end-sem test set (1,000 per route). PySpark <code>MLP</code> (FFN+BPN) leads parametric models on test (<b>{mlp_tm['macro_f1']:.4f}</b> Macro F1 vs. Mid-Sem LinearSVC <b>{svc_tm['macro_f1']:.4f}</b>; Diagnostic <b>{round(mlp_dm['accuracy']*120)}/120</b>). L2 TF-IDF features lift PySpark <code>NaiveBayes</code> to <b>{nb_tm['macro_f1']:.4f}</b> Test Macro F1 (OvR AUC <b>{nb_tm['ovr_roc_auc']:.4f}</b>, Diagnostic <b>{round(nb_dm['accuracy']*120)}/120</b>), while balanced <code>class_weight</code> yields <b>{rf_tm['macro_f1']:.4f}</b> for <code>RandomForest</code> and <b>{dt_tm['macro_f1']:.4f}</b> for <code>DecisionTree</code>.</p>
<table>
  <tr><th>Model</th><th>Val Acc</th><th>Val Macro F1</th><th>Test Acc</th><th>Test Macro F1</th><th>Direct F1</th><th>Internet F1</th><th>RAG F1</th><th>OvR AUC</th><th>Diag</th></tr>
  {eval_rows_html}
</table>
<img class="fig" src="{imgs['compare']}" alt="Model Comparison">
<img class="fig" src="{imgs['cm']}" alt="Confusion Matrices">
<img class="fig" src="{imgs['ga']}" alt="GA Bucket-Brigade Convergence">

<div class="pb"></div>
<h2>2.5 PySpark Execution Log and Pipeline Verification</h2>
<p><b>Verbatim PySpark {endsem_manifest['spark_version']} Terminal Run Output (runtime {endsem_manifest['total_wall_seconds']}s; source: <a href="{REPO_URL}/tree/main/scripts/phase_7_pyspark" style="color:#1d4ed8;text-decoration:none;">scripts/phase_7_pyspark</a>):</b></p>
<img class="fig" src="{imgs['term']}" alt="PySpark Terminal Execution Output">
<div class="pb"></div>
<h2>2.6 Concrete Model Prediction Explanations and Rationale</h2>
<img class="fig" src="{imgs['explain']}" alt="Prediction Explanations">
<h3>Prediction Rationale and Error Analysis (Cases 1&ndash;4)</h3>
{explain_cards_text}
</body></html>"""


if __name__ == "__main__":
    build_report()
