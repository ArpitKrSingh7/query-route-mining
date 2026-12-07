"""Generate the combined Mid-Semester (preserved report.pdf) + End-Semester LaTeX report and Markdown summary."""
import json
from pathlib import Path
import shutil
import subprocess
import pypdf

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


def _tex_esc(text: object) -> str:
    s = str(text)
    repl = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for k, v in repl:
        s = s.replace(k, v)
    return s


def _tex_code(text: object) -> str:
    return r"\texttt{" + _tex_esc(text) + "}"


def _fmt_pct_md(v) -> str:
    return f"{v * 100:.2f}%" if v is not None else "N/A"


def _fmt_pct_tex(v) -> str:
    return rf"{v * 100:.2f}\%" if v is not None else "--"


def _fmt_f1(v) -> str:
    return f"{v:.4f}" if v is not None else "--"


def _fmt_probs(probs: dict) -> str:
    return f"direct={probs['direct']:.3f}, internet={probs['internet']:.3f}, rag={probs['rag']:.3f}"


def _case_rationale(ex: dict) -> str:
    """Return a concise grounded explanation tying observed cues/splits to model predictions."""
    cid = ex["id"]
    p = ex["mlp_probabilities"]
    rf_p = ex.get("rf_probabilities", {})
    if cid == "endsem-test-direct-tatqa-0001":
        return (
            f"Although the TAT-QA prompt-context wrapper retains the header mentioning a stored "
            f"financial-report excerpt, the complete table is supplied inline inside user_context. "
            f"PySpark MLP (P(direct)={p['direct']:.3f}), Random Forest (P(direct)={rf_p.get('direct', 0):.3f}), "
            f"Decision Tree (cfi:route_hits_rag=0, cfi:route_hits_direct=14 > 4.5, struct:has_context=1), "
            f"and the top cosine nearest neighbors (cos=0.961) route to direct. By contrast, GA Bucket-Brigade "
            f"mispredicts rag because unpruned header bigram rules such as 'reference document' (bid=322.87) "
            f"and 'document' (bid=317.10) accumulate a higher combined bid than the table indicators."
        )
    if cid == "endsem-test-internet-0001":
        return (
            f"With an empty user_context and a request targeting ISRO's latest public official bulletin, "
            f"all four end-semester models agree on internet (MLP P(internet)={p['internet']:.3f}, Random Forest "
            f"P(internet)={rf_p.get('internet', 0):.3f}). The GA Bucket-Brigade fires explicit conjunctive cue rules "
            f"(cue:freshness AND shape:context:empty, bid=235.49) alongside prompt:w1:public (bid=135.27), while "
            f"the Decision Tree separates via cfi:route_hits_internet=6 > 0.5 and cluster:kmeans_7=1."
        )
    if cid == "endsem-test-rag-tatqa-0001":
        return (
            f"In this unseen TAT-QA question, user_context contains only the short 1-25 word pointer sentence "
            f"with no table attached. Every model predicts rag unanimously (MLP P(rag)={p['rag']:.3f}, Random "
            f"Forest P(rag)={rf_p.get('rag', 0):.3f}): the Decision Tree resolves at depth 1 on cfi:route_hits_rag=3 "
            f"> 0.5, the Bucket-Brigade activates shape:context_words:1-25 with cue:omission_ref, and all top-3 "
            f"cosine neighbors belong to withheld TAT-QA retrieval items (cos=0.774 to 0.789)."
        )
    return (
        f"This controlled diagnostic flips a named document query into direct by pasting the Q4 figure inline "
        f"('Quarterly Earnings Brief: Q4 revenue grew 14.2% YoY to $4.8B'). PySpark MLP (P(direct)={p['direct']:.3f}) "
        f"and GA Bucket-Brigade correctly route to direct because cue:supplied_evidence (bid=185.99) and "
        f"shape:context:present (bid=175.88) outbid the generic short-context prior shape:context_words:1-25 "
        f"(bid=175.64). Conversely, both Decision Tree and Random Forest (P(rag)={rf_p.get('rag', 0):.3f}) "
        f"misclassify rag because the root decision split triggers immediately when cfi:route_hits_rag = 1 > 0.5."
    )


def _find_tectonic() -> str:
    which_t = shutil.which("tectonic")
    if which_t:
        return which_t
    local_t = Path.home() / ".local/bin/tectonic"
    if local_t.exists():
        return str(local_t)
    raise FileNotFoundError("Could not locate tectonic executable.")


def _build_endsem_tex(
    mid_pages: int,
    dev_v1_audit: dict,
    endsem_manifest: dict,
    endsem_mining: dict,
    endsem_cluster: dict,
    endsem_eval: dict,
    test_audit: dict,
    train_v1_audit: dict,
) -> str:
    fm = endsem_manifest["feature_metadata"]
    fp = endsem_mining["fpgrowth"]
    dic = endsem_mining["dic"]
    cm = endsem_mining["cfi_mfi"]
    cfi_m = endsem_mining["cfi_classifier"]
    cl = endsem_cluster["clustering"]
    db = cl["dbscan"]
    sim_ev = endsem_cluster["similarity"]["nearest_neighbor_evaluation"]
    em = endsem_eval["endsem_models"]
    ms = endsem_eval["midsem_baseline_comparison"]
    ga = em["GA_BucketBrigade"]
    dt = em["DecisionTree_PySpark"]
    rf = em["RandomForest_PySpark"]
    nb = em["NaiveBayes_PySpark"]
    mlp = em["MLP_FFN_BPN_PySpark"]

    n_train = dev_v1_audit["splits"]["train"]["rows"]
    n_val = dev_v1_audit["splits"]["validation"]["rows"]
    n_test = test_audit["rows"]
    aux_dim = 8 + 2 + 3 + min(60, len(endsem_mining.get("cfi_feature_bank", [])))
    rf_dim = fm["dense_features_dim"] + aux_dim
    dt_dim = fm["total_tree_nb_features"] + aux_dim

    dic_rows_tex = "\n".join(
        f"  {t['step']} & P{t['partition']} & {t['partition_rows']:,} & {t['newly_promoted_to_DS']} "
        f"& {t['newly_finalized_SS']} & {t['pruned_SC']} & {t['active_DC']} & {t['active_DS']} & {t['total_SS']} \\\\"
        for t in dic["checkpoint_trace"]
    )

    cl_rows_list = []
    for k, lbl in [
        ("kmeans_k3", r"PySpark K-Means ($k=3$)"),
        ("kmeans_k8", r"PySpark K-Means ($k=8$)"),
        ("bisecting_kmeans_k3", r"PySpark Bisecting K-Means ($k=3$, Divisive)"),
        ("bisecting_kmeans_k8", r"PySpark Bisecting K-Means ($k=8$, Divisive)"),
    ]:
        c = cl[k]
        cl_rows_list.append(
            f"  {lbl} & {c['k']} & {c['silhouette_cosine']:.4f} & {c['wssse_training_cost']:.1f} "
            f"& {c['train_purity_vs_route']:.4f} & {c['train_nmi_vs_route']:.4f} & {c['train_ari_vs_route']:.4f} \\\\"
        )
    cl_rows_list.append(
        rf"  Spark RDD DBSCAN ($\varepsilon={db['eps']}$, $\mathrm{{minPts}}={db['min_pts']}$) & {db['clusters_found']} (+noise) "
        rf"& {db['silhouette_cosine_non_noise']:.4f} & -- & {db['purity_non_noise_vs_route']:.4f} "
        rf"& {db['nmi_all_vs_route']:.4f} & {db['noise_fraction']*100:.1f}\% noise \\\\"
    )
    cl_rows_tex = "\n".join(cl_rows_list)

    sim_rows_list = []
    for sp in ("validation", "test"):
        sp_lbl = "Validation" if sp == "validation" else "End-Sem Test"
        for sk, sl in (("cosine_5nn", r"Cosine 5-NN (BRPLSH / $L_2$)"), ("jaccard_5nn", r"Jaccard 5-NN (MinHashLSH)")):
            s = sim_ev[sp][sk]
            sv = s.get("mean_top1_cosine_sim", s.get("mean_top1_jaccard_sim"))
            sim_rows_list.append(
                f"  {sl} & {sp_lbl} & {_fmt_pct_tex(s['accuracy'])} & {_fmt_f1(s['macro_f1'])} "
                f"& {s['mean_neighbor_label_agreement']:.4f} & {sv:.4f} \\\\"
            )
    sim_rows_tex = "\n".join(sim_rows_list)

    eval_rows_list = []
    for title, rec in [
        (r"PySpark MLP (FFN+BPN)", mlp),
        (r"PySpark Multinomial Naive Bayes", nb),
        (r"GA Bucket-Brigade (Schema GA)", ga),
        (r"PySpark Random Forest", rf),
        (r"PySpark Decision Tree", dt),
    ]:
        m = rec["metrics"]
        vm, tm, dm = m["validation"], m["test"], m["diagnostic"]
        pr = tm["per_route"]
        auc = f"{tm['ovr_roc_auc']:.4f}" if tm.get("ovr_roc_auc") is not None else "--"
        bold_open = r"\textbf{" if rec is mlp else ""
        bold_close = "}" if rec is mlp else ""
        eval_rows_list.append(
            f"  {title} & {_fmt_pct_tex(vm['accuracy'])} & {_fmt_f1(vm['macro_f1'])} "
            f"& {_fmt_pct_tex(tm['accuracy'])} & {bold_open}{_fmt_f1(tm['macro_f1'])}{bold_close} "
            f"& {_fmt_f1(pr['direct']['f1'])} & {_fmt_f1(pr['internet']['f1'])} & {_fmt_f1(pr['rag']['f1'])} "
            f"& {auc} & {round(dm['accuracy']*120)}/120 \\\\"
        )
    eval_rows_list.append(r"  \midrule")
    for mkey, mlbl in [
        ("MidSem_LinearSVC", r"Mid-Sem LinearSVC (TF-IDF)"),
        ("MidSem_LogisticRegression", r"Mid-Sem Logistic Regression (TF-IDF)"),
        ("MidSem_ComplementNB", r"Mid-Sem Complement NB (TF-IDF)"),
    ]:
        vm, tm = ms[mkey]["validation"], ms[mkey]["test"]
        pr = tm["per_route"]
        eval_rows_list.append(
            f"  {mlbl} & {_fmt_pct_tex(vm['accuracy'])} & {_fmt_f1(vm['macro_f1'])} "
            f"& {_fmt_pct_tex(tm['accuracy'])} & {_fmt_f1(tm['macro_f1'])} "
            f"& {_fmt_f1(pr['direct']['f1'])} & {_fmt_f1(pr['internet']['f1'])} & {_fmt_f1(pr['rag']['f1'])} "
            f"& -- & -- \\\\"
        )
    eval_rows_tex = "\n".join(eval_rows_list)

    case_paras = []
    for idx, ex in enumerate(endsem_eval["prediction_explanations"], 1):
        rationale = _tex_esc(_case_rationale(ex))
        for tok in (
            "user_context", "direct", "internet", "rag",
            "cfi:route_hits_rag", "cfi:route_hits_direct", "cfi:route_hits_internet",
            "struct:has_context", "cluster:kmeans_7",
            "cue:freshness", "shape:context:empty", "prompt:w1:public",
            "shape:context_words:1-25", "cue:omission_ref",
            "cue:supplied_evidence", "shape:context:present",
        ):
            esc_tok = _tex_esc(tok)
            rationale = rationale.replace(esc_tok, _tex_code(tok).replace(":", r":\allowbreak "))
        case_paras.append(
            rf"\paragraph{{Case {idx} (\texttt{{{_tex_esc(ex['id'])}}}, {_tex_esc(ex['split'])}, true route: \texttt{{{_tex_esc(ex['true_route'])}}}).}}"
            + "\n"
            + rationale
        )
    cases_tex = "\n\n".join(case_paras)

    tex_tpl = r"""\documentclass[11pt,a4paper]{article}
\usepackage[a4paper,margin=24mm]{geometry}
\usepackage{booktabs}
\usepackage{array}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{placeins}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage[colorlinks=true,linkcolor=blue,urlcolor=blue,citecolor=blue]{hyperref}
\emergencystretch=1.5em
\renewcommand{\topfraction}{0.88}
\renewcommand{\textfraction}{0.10}
\renewcommand{\floatpagefraction}{0.80}

\begin{document}
\setcounter{page}{<<START_PAGE>>}
\setcounter{section}{8}
\setcounter{table}{6}
\setcounter{figure}{2}
\setcounter{equation}{6}

\begin{center}
{\LARGE \textbf{Part II: End-Semester Extension --- Post-Midsem Topics and Predictive Modeling in PySpark}}\\[1.1em]
\begin{tabular}{cc}
Faraz Nezami (CS23I1031) & Ayush Mishra (CS23I1058) \\
Arpit Kumar Singh (CS23I1022) & Abdur Rahim (CS23I1019)
\end{tabular}\\[0.5em]
Team 39 \quad|\quad CS5010 / 25CS5002 (Analytics and Systems of Big Data) \\
Code repository: \url{<<REPO_URL>>}
\end{center}
\vspace{0.6em}

\section{End-Semester Architecture and Post-Midsem Scope}

Part~I (Pages~1--<<MID_PAGES>>) reproduces our submitted Mid-Semester report verbatim, documenting dataset integration, SPMF frequent pattern mining, association-rule baselines, sparse linear models, and contextual cross-encoder diagnostics. Part~II extends that study to cover every topic introduced after the Mid-Semester examination---Dynamic Itemset Counting (DIC), Closed and Maximal Frequent Itemsets (CFI/MFI), Decision Trees, Random Forests, Bayesian Classification, Genetic Algorithms with Bucket-Brigade credit assignment, Feedforward Neural Networks with Backpropagation (FFN+BPN), partitional/hierarchical/density clustering, and locality-sensitive similarity measures---implemented in distributed Apache PySpark~<<SPARK_VER>>.

\subsection{New Algorithms Selected per Data Mining Task}

To satisfy the course requirement of applying a distinct post-midsem algorithm to each data mining task in PySpark, no Mid-Sem classifier or miner (\texttt{LinearSVC}, \texttt{LogisticRegression}, \texttt{ComplementNB}, SPMF \texttt{Eclat}, or SPMF \texttt{LCMFreq}) is reused as an End-Sem model. Mid-Sem models are retained strictly as frozen comparative baselines evaluated alongside the new PySpark implementations on the same unseen test split. Table~\ref{tab:task_mapping} maps each task to its post-midsem algorithm and lecture module.

\begin{table}[htbp]
\centering
\small
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.3cm}>{\raggedright\arraybackslash}p{4.0cm}>{\raggedright\arraybackslash}p{6.6cm}l@{}}
\toprule
Data Mining Task & Mid-Sem Algorithm & New End-Sem Algorithm (PySpark) & Syllabus \\
\midrule
Pattern Mining & SPMF FP-Growth, Eclat, LCMFreq; CBA & Spark \texttt{FPGrowth}, Spark RDD DIC, A-Close (CFI), Pincer-Search (MFI) & Lectures~8--12 \\
Clustering & None & PySpark \texttt{KMeans}, \texttt{BisectingKMeans}, Spark RDD DBSCAN & Lectures~20--21 \\
Similarity Search & None & Cosine (\texttt{BRPLSH} / $L_2$) and Jaccard (\texttt{MinHashLSH}) 5-NN & Lecture~22 \\
Classification & Sklearn LinearSVC, LogReg, CompNB & \texttt{DecisionTree}, \texttt{RandomForest}, \texttt{NaiveBayes}, \texttt{MLP}, GA Bucket-Brigade & Lectures~13--19 \\
\bottomrule
\end{tabular}
\caption{Post-midsem algorithms implemented in \texttt{scripts/phase\_7\_pyspark/} versus the Mid-Sem baselines.}
\label{tab:task_mapping}
\end{table}

\subsection{Reconstructed Development Pool, Unseen Test Set, and Spark Feature Pipeline}

For complete reproducibility in the public repository, local gitignored Phase~3 review ledgers were deterministically reconstructed via \texttt{scripts/phase\_3/reconstruct\_local\_inputs.py}, yielding <<POOL_ROWS>> training-pool examples across <<POOL_GROUPS>> dependency groups (14,935 Direct, 5,202 Internet, and 8,547 RAG, including 12 supplied-evidence counterparts). Grouped splitting assigns <<TRAIN_ROWS>> records to \texttt{train} and <<VAL_ROWS>> records (15.01\%) to \texttt{validation} while keeping shared source documents, identical prompts, and prompt trigram Jaccard~$\ge 0.85$ pairs together. All PySpark classifiers are tuned solely on \texttt{validation} and evaluated once on an independent balanced unseen test split (\texttt{endsem test}, <<TEST_ROWS>> records: 1,000 per route with zero exact or near-duplicate overlap against development) and on the 120-example diagnostic suite measuring paraphrase consistency and supplied-evidence flips.

Three leak-free Spark feature representations are fitted strictly on \texttt{train}:
\begin{enumerate}
\item \textbf{Interpretable unigram/bigram count vector (\texttt{tree\_features}, <<TREE_BASE_DIM>>~dims):} \texttt{RegexTokenizer}, \texttt{NGram(2)}, and \texttt{CountVectorizer} over prompt unigrams (<<P_V1>>), prompt bigrams (<<P_V2>>), context unigrams (<<C_V1>>), context bigrams (<<C_V2>>), plus 14 structural indicators (length statistics, context presence/omission markers, supplied-evidence cues, year/URL patterns). After concatenating <<AUX_DIM>> auxiliary End-Sem cluster and CFI features, Decision Tree consumes <<DT_DIM>> features.
\item \textbf{Normalized Naive Bayes vector (\texttt{nb\_features}):} Replacing raw integer character lengths with $L_2$-normalized TF-IDF token vectors concatenated with binary structural indicators prevents long passages from swamping multinomial token log-likelihoods.
\item \textbf{Standardized dense PCA vector (\texttt{dense\_features}, <<DENSE_DIM>>~dims):} \texttt{HashingTF}, \texttt{IDF}, $L_2$ \texttt{Normalizer}, rank-<<PCA_DIM>> distributed \texttt{PCA}, and zero-mean unit-variance \texttt{StandardScaler} produce the clean <<DENSE_DIM>>-dimensional input consumed directly by the feedforward \texttt{MLP} (\texttt{Multi\-layer\-Perceptron\-Classifier}); appending standardized cluster/CFI variables yields the <<RF_DIM>>-dimensional input used by Random Forest.
\end{enumerate}
Inverse-frequency class weights computed exclusively from \texttt{train} priors (52.1\% Direct, 18.1\% Internet, 29.8\% RAG) are passed via \texttt{weightCol} to Decision Tree, Random Forest, and Naive Bayes so the Direct majority prior does not dominate minority routes on the balanced test set.

\section{Post-Midsem Pattern Mining in PySpark}

\subsection{PySpark FP-Growth and Distributed Dynamic Itemset Counting}

Discrete mining transactions (\texttt{tx\_mining\_items}) pair 36-stopword-filtered unigrams from both text fields with length bins (\texttt{shape:*}) and semantic relationship cues (\texttt{cue:supplied\_evidence}, \texttt{cue:omission\_ref}, \texttt{cue:freshness}, \texttt{cue:doc\_ref}). At $\mathrm{minSupport}=<<FP_SUPP>>$ (support count <<DIC_SUPP_CNT>>) and maximum pattern length 3, PySpark \texttt{FPGrowth} extracts <<FP_TOTAL>> frequent itemsets (116 length-1, 439 length-2, 1,166 length-3) in <<FP_WALL>>~s and <<FP_RULES>> class association rules ($\mathrm{minConfidence}=<<FP_CONF>>$).

To implement Lecture~8 Dynamic Itemset Counting (DIC) natively across distributed storage, the <<TRAIN_ROWS>> training transactions are partitioned across $P=<<DIC_PARTS>>$ Spark RDD partitions. DIC starts counting 1-itemsets in the active Dashed Candidate set ($\mathrm{DC}$) and promotes any itemset crossing the partition-scaled threshold at checkpoints:
\begin{equation}
\mathrm{DC} \xrightarrow{\hat{n}(S) \ge \lceil \mathrm{minSupp} \cdot N_{\mathrm{seen}} \rceil} \mathrm{DS} \xrightarrow{\text{full pass without falling}} \mathrm{SS},
\end{equation}
adding supersets early rather than synchronizing at whole-dataset pass boundaries. As shown in Table~\ref{tab:dic_trace}, partitioned Spark RDD DIC requires <<DIC_WALL>>~s, discovers <<DIC_TOTAL>> patterns across nine checkpoint steps, and agrees 100\% with PySpark \texttt{FPGrowth} (\texttt{exact\_match\_with\_fpgrowth = True}).

\begin{table}[htbp]
\centering
\small
\begin{tabular}{rrrrrrrrr}
\toprule
Step & Partition & Rows & $\mathrm{DC}\to\mathrm{DS}$ & Finalized $\mathrm{SS}$ & Pruned $\mathrm{SC}$ & Active $\mathrm{DC}$ & Active $\mathrm{DS}$ & Cumulative $\mathrm{SS}$ \\
\midrule
<<DIC_ROWS>>
\bottomrule
\end{tabular}
\caption{Spark RDD Dynamic Itemset Counting (DIC) checkpoint progression across four training partitions ($\mathrm{minSupport} = <<DIC_SUPP_CNT>>$ counts / $0.02002$).}
\label{tab:dic_trace}
\end{table}

\subsection{Closed (A-Close) and Maximal (Pincer-Search) Frequent Itemsets}

Post-midsem Lectures~10--12 motivate lossless and lossy pattern compression. Applying an A-Close closed-set filter discards any frequent itemset having an immediate superset with identical support count ($\exists S' \supset S,\; n(S') = n(S)$), compressing the <<CM_TOTAL>> frequent patterns to <<CFI_CNT>> Closed Frequent Itemsets (CFIs, <<CFI_RATIO>>$\times$ lossless reduction). Applying a Pincer-Search maximality filter retains only patterns with no frequent proper superset, yielding <<MFI_CNT>> Maximal Frequent Itemsets (MFIs, <<MFI_RATIO>>$\times$ compression). Ordering <<CFI_NUM_RULES>> non-redundant CFI rules by confidence, lift, and support (defaulting to \texttt{direct}) forms a transparent associative classifier achieving Validation Macro~F1~<<CFI_VAL_F1>> and End-Sem Test Macro~F1~<<CFI_TEST_F1>> with <<CFI_COV>>\% rule coverage.

\section{Unsupervised Clustering and Similarity Measures}

\subsection{K-Means, Divisive Bisecting K-Means, and Spark RDD DBSCAN}

An initial diagnostic revealed that running clustering on high-dimensional structural vectors (\texttt{dense\_l2}) merged unrelated queries that happened to share empty-context padding, collapsing DBSCAN Silhouette to negative territory. Performing all distance computations on the $L_2$-normalized <<PCA_DIM>>-dimensional PCA subspace (\texttt{pca\_l2}) resolved that structural artifact. We trained PySpark partitional \texttt{KMeans} ($k=3,8$, cosine measure, $\mathrm{maxIter}=40$), top-down hierarchical \texttt{BisectingKMeans} ($k=3,8$), and a distributed Spark RDD exact $\varepsilon$-neighborhood DBSCAN implementation where point $x$ is classified as core when
\begin{equation}
\bigl|\{\,y \in \mathcal{D}_{\mathrm{train}} : 1 - \langle \hat{\mathbf{z}}_x, \hat{\mathbf{z}}_y \rangle \le \varepsilon \,\}\bigr| \ge \mathrm{minPts},
\end{equation}
using normalized PCA vectors $\hat{\mathbf{z}}$ with $\mathrm{minPts}=<<DB_MINPTS>>$ and selecting $\varepsilon=<<DB_EPS>>$ from a candidate sweep over $\{0.70, 0.68, 0.66, 0.64, 0.62\}$. Unseen validation and test instances are assigned to the cluster of their nearest core point within $\varepsilon$ or labeled noise ($-1$).

\begin{table}[htbp]
\centering
\small
\begin{tabular}{lrrrrrr}
\toprule
Algorithm & Clusters & Cos.~Sil. & WSSSE & Purity & NMI & ARI / Noise \\
\midrule
<<CL_ROWS>>
\bottomrule
\end{tabular}
\caption{PySpark partitional, divisive hierarchical, and density-based clustering on \texttt{pca\_l2} (<<TRAIN_ROWS>> training rows).}
\label{tab:clustering}
\end{table}

As summarized in Table~\ref{tab:clustering} and visualized in Figure~\ref{fig:clustering}, \texttt{KMeans} ($k=8$) attains Cosine Silhouette <<KM8_SIL>>, cluster Purity <<KM8_PUR>> (validation <<KM8_VPUR>>), and NMI <<KM8_NMI>>. Hierarchical \texttt{BisectingKMeans} ($k=8$) isolates the QASPER and TAT-QA retrieval sub-manifolds cleanly (Purity <<BK8_PUR>>). Spark RDD DBSCAN separates <<DB_CL>> dense document-retrieval cores (<<DB_CORE>> core and <<DB_BORDER>> border points) with non-noise Cosine Silhouette <<DB_SIL>> and assigns <<DB_NOISE>> sparse general or open-web queries (<<DB_NF>>\%) to noise. Cluster membership indicators and the DBSCAN noise flag become informative unsupervised features for downstream tree and neural routing.

\begin{figure}[htb!]
\centering
\includegraphics[width=0.92\linewidth]{../artifacts/endsem/clustering/clusters_comparison.png}
\caption{Two-dimensional Spark PCA projection comparing ground-truth query routes (top-left) against PySpark K-Means $k=3$ (top-right), divisive Bisecting K-Means $k=8$ (bottom-left), and Spark RDD DBSCAN at $\varepsilon=0.700$ (bottom-right).}
\label{fig:clustering}
\end{figure}

\subsection{Cosine and Jaccard 5-NN Similarity Retrieval}

Following Lecture~22, two similarity functions were evaluated via PySpark LSH models (bucketed random projection \texttt{BRPLSH} with bucketLength $0.6$ and 5 hash tables for cosine similarity; \texttt{MinHashLSH} with 5 hash tables over \texttt{tx\_vec} for token-set Jaccard similarity) followed by exact top-5 nearest-neighbor route voting against \texttt{train} (Table~\ref{tab:similarity}). Cosine 5-NN transfers strongly to the disjoint unseen test set (<<COS_T_ACC>>\% accuracy, Macro~F1~<<COS_T_F1>>, mean neighbor agreement <<COS_T_AGR>>) because distributed PCA+TF-IDF captures paraphrased numeric and financial tables without relying on exact surface tokens, whereas Jaccard 5-NN achieves higher validation accuracy (<<JAC_V_ACC>>\%) on near-family phrasing yet drops to <<JAC_T_ACC>>\% on unseen wording shifts.

\begin{table}[htbp]
\centering
\small
\begin{tabular}{llrrrr}
\toprule
Similarity Measure & Split & 5-NN Acc & 5-NN Macro F1 & Neighbor Agree & Mean Top-1 Sim \\
\midrule
<<SIM_ROWS>>
\bottomrule
\end{tabular}
\caption{Nearest-neighbor routing accuracy and label agreement for Cosine (\texttt{BRPLSH}/$L_2$) and Jaccard (\texttt{MinHashLSH}) metrics.}
\label{tab:similarity}
\end{table}
\FloatBarrier

\section{Supervised Models, Neural Network, and Genetic Learning}

\subsection{Class-Weighted Decision Trees, Random Forests, and Naive Bayes}

PySpark \texttt{DecisionTreeClassifier} tunes $\mathrm{impurity}\in\{\mathrm{gini},\mathrm{entropy}\}$ and $\mathrm{maxDepth}\in\{10,14,18\}$ over <<DT_DIM>> interpretable features (\texttt{tree\_features} augmented with cluster and CFI indicators). Weighted Shannon entropy at node $S$,
\begin{equation}
H(S) = -\sum_{k \in \mathcal{Y}} \tilde{p}_k \log_2 \tilde{p}_k, \qquad \tilde{p}_k = \frac{\sum_{i\in S} w_i \mathbf{1}[y_i=k]}{\sum_{i\in S} w_i},
\end{equation}
starts at $\log_2(3) \approx 1.585$ bits when inverse-frequency weights equalize class mass. Validation selects $\mathrm{impurity}=\mathrm{entropy}$ and $\mathrm{maxDepth}=14$ (<<DT_NODES>> tree nodes), improving over weighted Gini runs and reaching Test Macro~F1~<<DT_TEST_F1>>. PySpark \texttt{RandomForestClassifier} searches $\mathrm{numTrees}\in\{80,120\}$ and $\mathrm{maxDepth}\in\{12,16\}$ with $\mathrm{featureSubsetStrategy}=0.25$ on the <<RF_DIM>>-dimensional standardized dense representation, reaching OvR ROC-AUC <<RF_TEST_AUC>> and Test Macro~F1~<<RF_TEST_F1>>. PySpark Multinomial \texttt{NaiveBayes} tunes Laplace smoothing across $\{0.05, 0.2, 0.5, 1.0, 2.0\}$ on normalized TF-IDF plus binary cues; $\alpha=0.05$ yields Validation Macro~F1~<<NB_VAL_F1>>, Test Macro~F1~<<NB_TEST_F1>>, and the highest diagnostic score overall (<<NB_DIAG>>/120).

\subsection{Feedforward Neural Network (FFN+BPN) with Equal-Class Oversampling}

To avoid activation saturation from rare unscaled binary pattern indicators observed in earlier pilots, PySpark \texttt{MLP} (\texttt{Multi\-layer\-Perceptron\-Classifier}) trains strictly on the clean <<DENSE_DIM>>-dimensional standardized PCA and structural vector (\texttt{dense\_features}) under deterministic equal-class oversampling ($\mathrm{maxIter}=160$, $\mathrm{blockSize}=256$, $\mathrm{tol}=10^{-5}$). Between $[94,64,32,3]$ (Validation Macro~F1~0.9277) and $[94,96,48,3]$ (0.9337), validation selects the wider network trained via multinomial cross-entropy and backpropagation. On the disjoint 3,000-row unseen test set, PySpark MLP achieves the highest parametric accuracy and Macro~F1 at \textbf{<<MLP_TEST_F1>>} (<<MLP_TEST_ACC>>\% accuracy, OvR ROC-AUC~<<MLP_TEST_AUC>>), outperforming the strongest Mid-Sem linear classifier (\texttt{LinearSVC}, <<SVC_TEST_F1>>).

\subsection{Bucket-Brigade Credit Assignment and Schema Genetic Algorithm}

Combining Lectures~15--17, we construct a Michalewicz/Goldberg-style classifier system over <<GA_CAND>> candidate rules blending top CFI association rules, cue rules, high-lift unigrams, and low-confidence decoys to stress-test credit assignment. Each rule $r$ starts at equal strength $S_r = 60.0$ with specificity $\sigma_r \in [0.333, 0.900]$ and bids proportionally to its strength and specificity:
\begin{equation}
\mathrm{bid}(r) = 0.015\,(0.5 + \sigma_r)\,S_r.
\end{equation}
Across six decaying learning-rate epochs ($\eta_t = 0.72^t$) on class-balanced 2,700-row sweeps, matched rules predicting the winning class pay half their bid as tax and share class-inverse rewards ($\Delta S_r = -0.5\,\mathrm{bid}(r) + R_y$), while incorrect winning rules decay and matched rules advocating the true label receive positive credit. A Schema Genetic Algorithm (population 32, 24 generations, 3-tournament selection, one-point crossover $p_c=0.8$, bit-flip mutation $2/L$) then searches binary rule masks $\mathbf{m} \in \{0,1\}^{<<GA_CAND>>}$ maximizing Macro~F1 with mild parsimony pressure:
\begin{equation}
f(\mathbf{m}) = \mathrm{MacroF1}(\mathbf{m}) + 0.015\left(1 - \frac{1}{L}\sum_{j=1}^L m_j\right).
\end{equation}
Evolution compacts the rule base from <<GA_CAND>> candidates down to <<GA_ACTIVE>> active rules (Figure~\ref{fig:ga_curve}), lifting Validation Macro~F1 to <<GA_VAL_F1>>, Test Macro~F1 to <<GA_TEST_F1>>, and diagnostic score to <<GA_DIAG>>/120.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.96\linewidth]{../artifacts/endsem/evaluation/ga_fitness_curve.png}
\caption{Left: Bucket-Brigade balanced-probe accuracy and Macro F1 across six credit-assignment epochs. Right: Schema GA best and population mean fitness over 24 generations selecting <<GA_ACTIVE>> active rules.}
\label{fig:ga_curve}
\end{figure}

\subsection{Unified Model Evaluation}

Table~\ref{tab:final_eval} and Figures~\ref{fig:model_cmp}--\ref{fig:cms} summarize all five End-Sem models alongside the three frozen Mid-Sem text models. While \texttt{MidSem LinearSVC} leads validation (0.9660) on in-distribution text and achieves 1.0000 F1 on test Internet queries, its RAG recall on unseen TAT-QA phrasings drops to 81.3\% (0.8944 RAG F1), lowering its test Macro~F1 to <<SVC_TEST_F1>>. By operating in standardized dense PCA+structural space with balanced training sampling, PySpark MLP generalizes evenly across all three unseen routes (<<MLP_DIR_F1>> Direct, <<MLP_INT_F1>> Internet, <<MLP_RAG_F1>> RAG).

\begin{table}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4.2pt}
\begin{tabular}{lrrrrrrrrr}
\toprule
Model & Val Acc & Val F1 & Test Acc & Test F1 & Direct & Internet & RAG & AUC & Diag \\
\midrule
<<EVAL_ROWS>>
\bottomrule
\end{tabular}
\caption{Unified comparison of End-Sem PySpark/GA models and frozen Mid-Sem baselines across validation (<<VAL_ROWS>>), unseen balanced test (<<TEST_ROWS>>), and controlled boundary diagnostic (120) splits. Route columns report unseen test F1.}
\label{tab:final_eval}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.96\linewidth]{../artifacts/endsem/evaluation/model_comparison.png}
\caption{Validation versus unseen End-Sem test Macro F1 comparison across Mid-Sem baselines and End-Sem PySpark classifiers.}
\label{fig:model_cmp}
\end{figure}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.98\linewidth]{../artifacts/endsem/evaluation/confusion_matrices.png}
\caption{Unseen balanced test-set confusion matrices (1,000 queries per route) for the five End-Sem algorithms and the strongest Mid-Sem text baseline (\texttt{LinearSVC}).}
\label{fig:cms}
\end{figure}
\FloatBarrier

\section{Pipeline Verification and Prediction Explanations}

\subsection{End-to-End PySpark Execution Output}

Figure~\ref{fig:spark_log} captures the verbatim PySpark~<<SPARK_VER>> terminal execution log recorded across Stages~1--5 (total runtime <<TOTAL_WALL>>~s), verifying exact itemset agreement between PySpark \texttt{FPGrowth} and Spark RDD DIC, unsupervised clustering quality metrics, LSH nearest-neighbor retrieval scores, and unified test evaluations.

\begin{figure}[htb!]
\centering
\includegraphics[width=0.95\linewidth]{../artifacts/endsem/evaluation/spark_execution_screenshot.png}
\caption{Captured terminal log of the end-semester PySpark runner (\texttt{run\_endsem\_pipeline.py}) executing all five PySpark stages to completion in <<TOTAL_WALL>>~s.}
\label{fig:spark_log}
\end{figure}
\FloatBarrier

\subsection{Case-Level Prediction Explanations and Error Analysis}

To satisfy interpretability requirements and inspect boundary behavior directly, Figure~\ref{fig:explanations} displays side-by-side prediction traces across four representative cases drawn from the unseen test set and the 120-case diagnostic suite: MLP softmax probabilities, exact Decision Tree split paths with entropy values, winning Bucket-Brigade rules with learned bid weights, and top-3 PySpark cosine nearest neighbors.

\begin{figure}[htb!]
\centering
\includegraphics[width=0.86\linewidth]{../artifacts/endsem/evaluation/prediction_explanations_screenshot.png}
\caption{Concrete prediction traces combining PySpark MLP probabilities, Decision Tree entropy paths, GA Bucket-Brigade rule bids, and top-3 cosine nearest neighbors for four test and diagnostic queries.}
\label{fig:explanations}
\end{figure}
\FloatBarrier

<<CASES_TEX>>

\section{Conclusion, Limitations, and Reproducibility}

The End-Semester PySpark extension demonstrates that distributed frequent itemset mining, partition-level DIC, lossless CFI compression, subspace-normalized clustering, and LSH similarity search can be unified within a single reproducible workflow. On the unseen 3,000-row balanced test set, the class-balanced PySpark MLP (\texttt{FFN+BPN}) raises Macro~F1 from <<SVC_TEST_F1>> (\texttt{MidSem LinearSVC}) to <<MLP_TEST_F1>> by balancing recall across unseen TAT-QA retrieval items and Direct tables, while Multinomial Naive Bayes achieves <<NB_DIAG>>/120 on controlled paraphrase/evidence diagnostics once raw character lengths are replaced by $L_2$-normalized TF-IDF.

Several limitations noted in Part~I remain pertinent. First, while inverse-frequency class weights and equal-class oversampling substantially improve recall on balanced unseen evaluation, MLP and tree posterior probabilities are calibrated to uniform priors rather than observed traffic priors. Second, as Case~1 and Case~4 illustrate, tree splits trained directly on aggregated CFI rule counts can over-rely on shallow shortcut features (\texttt{cfi:route\_hits\_rag > 0.500}) when a supplied excerpt contains prompt terminology associated with RAG, whereas contextual neural features and explicit \texttt{cue:supplied\_evidence} rules recover the correct policy decision.

\paragraph{Code and Reproducibility.}
All End-Semester PySpark scripts (\texttt{scripts/phase\_7\_pyspark/}), deterministic local input reconstruction (\texttt{reconstruct\_local\_inputs.py} in Phase~3), Mid-Semester runners, and report build scripts are maintained at \url{<<REPO_URL>>}. Running the Phase~3 reconstruction, PySpark pipeline, and report generator reproduces all metrics, figures, and this compiled LaTeX report end-to-end.

\begin{thebibliography}{99}
\setcounter{enumiv}{13}
\setlength{\itemsep}{2pt}
\setlength{\parskip}{0pt}
\bibitem{agrawal1994fast}
Rakesh Agrawal and Ramakrishnan Srikant.
\newblock Fast algorithms for mining association rules in large databases.
\newblock In \emph{Proceedings of VLDB}, pages 487--499, 1994.

\bibitem{brin1997dic}
Sergey Brin, Rajeev Motwani, Jeffrey~D. Ullman, and Shalom Tsur.
\newblock Dynamic itemset counting and implication rules for market basket data.
\newblock In \emph{Proceedings of ACM SIGMOD}, pages 255--264, 1997.

\bibitem{ester1996dbscan}
Martin Ester, Hans-Peter Kriegel, J\"org Sander, and Xiaowei Xu.
\newblock A density-based algorithm for discovering clusters in large spatial databases with noise.
\newblock In \emph{Proceedings of KDD}, pages 226--231, 1996.

\bibitem{goldberg1989ga}
David~E. Goldberg.
\newblock \emph{Genetic Algorithms in Search, Optimization, and Machine Learning}.
\newblock Addison-Wesley, 1989.

\bibitem{pasquier1999discovering}
Nicolas Pasquier, Yves Bastide, Rafik Taouil, and Lotfi Lakhal.
\newblock Discovering frequent closed itemsets for association rules.
\newblock In \emph{Proceedings of ICDT}, pages 398--416, 1999.

\bibitem{zaharia2016spark}
Matei Zaharia, Reynold~S. Xin, Patrick Wendell, Tathagata Das, Michael Armbrust, Ankur Dave, Xiangrui Meng, Josh Rosen, Shivaram Venkataraman, Michael~J. Franklin, et~al.
\newblock Apache Spark: A unified engine for big data processing.
\newblock \emph{Communications of the ACM}, 59(11):56--65, 2016.
\end{thebibliography}

\end{document}
"""
    cos_t = sim_ev["test"]["cosine_5nn"]
    jac_v = sim_ev["validation"]["jaccard_5nn"]
    jac_t = sim_ev["test"]["jaccard_5nn"]
    repl = {
        "<<START_PAGE>>": str(mid_pages + 1),
        "<<MID_PAGES>>": str(mid_pages),
        "<<REPO_URL>>": REPO_URL,
        "<<SPARK_VER>>": str(endsem_manifest["spark_version"]),
        "<<POOL_ROWS>>": f"{train_v1_audit['rows']:,}",
        "<<POOL_GROUPS>>": f"{train_v1_audit['grouping']['groups']:,}",
        "<<TRAIN_ROWS>>": f"{n_train:,}",
        "<<VAL_ROWS>>": f"{n_val:,}",
        "<<TEST_ROWS>>": f"{n_test:,}",
        "<<TREE_BASE_DIM>>": f"{fm['total_tree_nb_features']:,}",
        "<<P_V1>>": str(fm["prompt_vocab_size"]),
        "<<P_V2>>": str(fm["prompt_bigram_vocab_size"]),
        "<<C_V1>>": str(fm["ctx_vocab_size"]),
        "<<C_V2>>": str(fm["ctx_bigram_vocab_size"]),
        "<<AUX_DIM>>": str(aux_dim),
        "<<DT_DIM>>": f"{dt_dim:,}",
        "<<DENSE_DIM>>": str(fm["dense_features_dim"]),
        "<<PCA_DIM>>": str(fm["pca_dim"]),
        "<<RF_DIM>>": str(rf_dim),
        "<<FP_SUPP>>": str(fp["min_support_fraction"]),
        "<<DIC_SUPP_CNT>>": str(dic["min_support_count"]),
        "<<FP_TOTAL>>": f"{fp['total_frequent_itemsets_len_le_3']:,}",
        "<<FP_WALL>>": str(fp["unlabeled_wall_seconds"]),
        "<<FP_RULES>>": f"{fp['spark_route_rules_extracted']:,}",
        "<<FP_CONF>>": str(fp["min_confidence"]),
        "<<DIC_PARTS>>": str(dic["num_intervals"]),
        "<<DIC_WALL>>": str(dic["wall_seconds"]),
        "<<DIC_TOTAL>>": f"{dic['total_frequent_patterns']:,}",
        "<<DIC_ROWS>>": dic_rows_tex,
        "<<CM_TOTAL>>": f"{cm['total_frequent']:,}",
        "<<CFI_CNT>>": f"{cm['cfi_count']:,}",
        "<<CFI_RATIO>>": str(cm["cfi_compression_ratio"]),
        "<<MFI_CNT>>": f"{cm['mfi_count']:,}",
        "<<MFI_RATIO>>": str(cm["mfi_compression_ratio"]),
        "<<CFI_NUM_RULES>>": str(cfi_m["num_rules"]),
        "<<CFI_VAL_F1>>": f"{cfi_m['metrics']['validation']['macro_f1']:.4f}",
        "<<CFI_TEST_F1>>": f"{cfi_m['metrics']['test']['macro_f1']:.4f}",
        "<<CFI_COV>>": f"{cfi_m['metrics']['test']['rule_coverage']*100:.2f}",
        "<<DB_MINPTS>>": str(db["min_pts"]),
        "<<DB_EPS>>": str(db["eps"]),
        "<<CL_ROWS>>": cl_rows_tex,
        "<<KM8_SIL>>": f"{cl['kmeans_k8']['silhouette_cosine']:.4f}",
        "<<KM8_PUR>>": f"{cl['kmeans_k8']['train_purity_vs_route']:.4f}",
        "<<KM8_VPUR>>": f"{cl['kmeans_k8']['val_purity_vs_route']:.4f}",
        "<<KM8_NMI>>": f"{cl['kmeans_k8']['train_nmi_vs_route']:.4f}",
        "<<BK8_PUR>>": f"{cl['bisecting_kmeans_k8']['train_purity_vs_route']:.4f}",
        "<<DB_CL>>": str(db["clusters_found"]),
        "<<DB_CORE>>": f"{db['core_points']:,}",
        "<<DB_BORDER>>": f"{db['border_points']:,}",
        "<<DB_SIL>>": f"{db['silhouette_cosine_non_noise']:.4f}",
        "<<DB_NOISE>>": f"{db['noise_points']:,}",
        "<<DB_NF>>": f"{db['noise_fraction']*100:.1f}",
        "<<COS_T_ACC>>": f"{cos_t['accuracy']*100:.2f}",
        "<<COS_T_F1>>": f"{cos_t['macro_f1']:.4f}",
        "<<COS_T_AGR>>": f"{cos_t['mean_neighbor_label_agreement']:.4f}",
        "<<JAC_V_ACC>>": f"{jac_v['accuracy']*100:.2f}",
        "<<JAC_T_ACC>>": f"{jac_t['accuracy']*100:.2f}",
        "<<SIM_ROWS>>": sim_rows_tex,
        "<<DT_NODES>>": str(dt["num_nodes"]),
        "<<DT_TEST_F1>>": f"{dt['metrics']['test']['macro_f1']:.4f}",
        "<<RF_TEST_AUC>>": f"{rf['metrics']['test']['ovr_roc_auc']:.4f}",
        "<<RF_TEST_F1>>": f"{rf['metrics']['test']['macro_f1']:.4f}",
        "<<NB_VAL_F1>>": f"{nb['metrics']['validation']['macro_f1']:.4f}",
        "<<NB_TEST_F1>>": f"{nb['metrics']['test']['macro_f1']:.4f}",
        "<<NB_DIAG>>": str(round(nb["metrics"]["diagnostic"]["accuracy"] * 120)),
        "<<MLP_TEST_F1>>": f"{mlp['metrics']['test']['macro_f1']:.4f}",
        "<<MLP_TEST_ACC>>": f"{mlp['metrics']['test']['accuracy']*100:.2f}",
        "<<MLP_TEST_AUC>>": f"{mlp['metrics']['test']['ovr_roc_auc']:.4f}",
        "<<MLP_DIR_F1>>": f"{mlp['metrics']['test']['per_route']['direct']['f1']:.4f}",
        "<<MLP_INT_F1>>": f"{mlp['metrics']['test']['per_route']['internet']['f1']:.4f}",
        "<<MLP_RAG_F1>>": f"{mlp['metrics']['test']['per_route']['rag']['f1']:.4f}",
        "<<SVC_TEST_F1>>": f"{ms['MidSem_LinearSVC']['test']['macro_f1']:.4f}",
        "<<GA_CAND>>": str(ga["candidate_rules"]),
        "<<GA_ACTIVE>>": str(ga["selected_active_rules"]),
        "<<GA_VAL_F1>>": f"{ga['metrics']['validation']['macro_f1']:.4f}",
        "<<GA_TEST_F1>>": f"{ga['metrics']['test']['macro_f1']:.4f}",
        "<<GA_DIAG>>": str(round(ga["metrics"]["diagnostic"]["accuracy"] * 120)),
        "<<EVAL_ROWS>>": eval_rows_tex,
        "<<TOTAL_WALL>>": str(endsem_manifest["total_wall_seconds"]),
        "<<CASES_TEX>>": cases_tex,
    }
    for k, v in repl.items():
        tex_tpl = tex_tpl.replace(k, v)
    return tex_tpl


def _write_markdown_summary(
    md_path: Path,
    project: Path,
    train_v1_audit: dict,
    dev_v1_audit: dict,
    endsem_manifest: dict,
    endsem_mining: dict,
    endsem_cluster: dict,
    endsem_eval: dict,
) -> None:
    fm = endsem_manifest["feature_metadata"]
    fp = endsem_mining["fpgrowth"]
    dic = endsem_mining["dic"]
    cm = endsem_mining["cfi_mfi"]
    cfi_m = endsem_mining["cfi_classifier"]
    cl = endsem_cluster["clustering"]
    db = cl["dbscan"]
    sim_ev = endsem_cluster["similarity"]["nearest_neighbor_evaluation"]
    em = endsem_eval["endsem_models"]
    ms = endsem_eval["midsem_baseline_comparison"]

    md = [
        "# Query Route Mining: Mid-Semester and End-Semester Project Report",
        "",
        "**Course:** CS5010 / 25CS5002 (Analytics and Systems of Big Data)  ",
        f"**Team 39:** {', '.join(TEAM_MEMBERS)}  ",
        f"**Repository:** [{REPO_URL}]({REPO_URL})  ",
        "**Mid-Semester PDF:** [`reports/report.pdf`](reports/report.pdf) (Pages 1-12 of `Query_Route_Mining_Final_Report.pdf`)  ",
        f"**End-Semester Stack:** PySpark {endsem_manifest['spark_version']} + Schema GA / Bucket-Brigade",
        "",
        "---",
        "",
        "# Part I: Mid-Semester Submission Summary (`reports/report.pdf`, Pages 1-12)",
        "",
        "The verbatim 12-page Mid-Semester LaTeX paper (`reports/report.pdf`) forms Pages 1-12 of the combined PDF submission, covering KDD formulation (`direct`, `internet`, `rag`), SPMF frequent itemset benchmarking (`FP-Growth`, `Eclat`, `LCMFreq`), bounded class-association rules, sparse TF-IDF linear baselines, relationship-FIM ablations (`SVM + relationship FIM` 0.6834 vs. individual-item control 0.614), `MiniLM-L12-H384` cross-encoder comparison (`CE+FIM` 0.7585 source F1), and behavioral error analysis on controlled sufficiency/conflict suites.",
        "",
        "---",
        "",
        f"# Part II: End-Semester Extension in PySpark {endsem_manifest['spark_version']} (Pages 13+)",
        "",
        "## Section 9: Architecture, Feature Pipeline, and Post-Midsem Mapping",
        f"- **DataFrames & Split:** Reconstructed public v1 pool via `scripts/phase_3/reconstruct_local_inputs.py` yields **{train_v1_audit['rows']:,}** rows ({dev_v1_audit['splits']['train']['rows']:,} train / {dev_v1_audit['splits']['validation']['rows']:,} val across {train_v1_audit['grouping']['groups']:,} groups), evaluated against the balanced unseen **3,000-row test set** (1,000 per route) and **120-case diagnostic suite**.",
        f"- **PySpark Transformers:** `RegexTokenizer` + `NGram(2)` + `CountVectorizer` (`{fm['total_tree_nb_features']:,}` tree features), L2-normalized TF-IDF + binary structural indicators for `NaiveBayes`, `HashingTF` + `IDF` + `Normalizer` + `PCA(k={fm['pca_dim']})` + `StandardScaler` (`{fm['dense_features_dim']}` dense features), and train-only inverse-frequency `class_weight`.",
        "",
        "## Section 10: Post-Midsem Pattern Mining (`FPGrowth`, `DIC`, `A-Close CFI`, `Pincer MFI`)",
        f"- PySpark `FPGrowth` (`minSupport={fp['min_support_fraction']}`) mined **{fp['total_frequent_itemsets_len_le_3']:,}** itemsets in **{fp['unlabeled_wall_seconds']}s** and **{fp['spark_route_rules_extracted']:,}** class rules.",
        f"- 4-partition Spark RDD `DIC` (threshold `{dic['min_support_count']}`) mined **{dic['total_frequent_patterns']:,}** patterns in **{dic['wall_seconds']}s** (`exact_match_with_fpgrowth = {dic['exact_match_with_fpgrowth']}`).",
        f"- `CFI` / `MFI`: **{cm['cfi_count']:,} CFI** (**{cm['cfi_compression_ratio']}x** lossless compression) and **{cm['mfi_count']:,} MFI** (**{cm['mfi_compression_ratio']}x** compression); {cfi_m['num_rules']} ordered CFI rules scored Val Macro F1 **{_fmt_f1(cfi_m['metrics']['validation']['macro_f1'])}** and Test Macro F1 **{_fmt_f1(cfi_m['metrics']['test']['macro_f1'])}**.",
        "",
        "## Section 11: Clustering (`KMeans`, `BisectingKMeans`, `DBSCAN`) & 5-NN Similarity",
        "| Algorithm | Clusters | Cos. Sil | WSSSE | Purity | NMI | Notes |",
        "|---|---:|---:|---:|---:|---:|---|",
        f"| PySpark `KMeans` (k=3) | 3 | {cl['kmeans_k3']['silhouette_cosine']:.4f} | {cl['kmeans_k3']['wssse_training_cost']:.1f} | {cl['kmeans_k3']['train_purity_vs_route']:.4f} | {cl['kmeans_k3']['train_nmi_vs_route']:.4f} | ARI={cl['kmeans_k3']['train_ari_vs_route']:.4f} |",
        f"| PySpark `KMeans` (k=8) | 8 | {cl['kmeans_k8']['silhouette_cosine']:.4f} | {cl['kmeans_k8']['wssse_training_cost']:.1f} | {cl['kmeans_k8']['train_purity_vs_route']:.4f} | {cl['kmeans_k8']['train_nmi_vs_route']:.4f} | ARI={cl['kmeans_k8']['train_ari_vs_route']:.4f} |",
        f"| PySpark `BisectingKMeans` (k=3) | 3 | {cl['bisecting_kmeans_k3']['silhouette_cosine']:.4f} | {cl['bisecting_kmeans_k3']['wssse_training_cost']:.1f} | {cl['bisecting_kmeans_k3']['train_purity_vs_route']:.4f} | {cl['bisecting_kmeans_k3']['train_nmi_vs_route']:.4f} | ARI={cl['bisecting_kmeans_k3']['train_ari_vs_route']:.4f} |",
        f"| PySpark `BisectingKMeans` (k=8) | 8 | {cl['bisecting_kmeans_k8']['silhouette_cosine']:.4f} | {cl['bisecting_kmeans_k8']['wssse_training_cost']:.1f} | {cl['bisecting_kmeans_k8']['train_purity_vs_route']:.4f} | {cl['bisecting_kmeans_k8']['train_nmi_vs_route']:.4f} | ARI={cl['bisecting_kmeans_k8']['train_ari_vs_route']:.4f} |",
        f"| Spark RDD `DBSCAN` (eps={db['eps']}, minPts={db['min_pts']}) | {db['clusters_found']} (+noise) | {db['silhouette_cosine_non_noise']:.4f} | N/A | {db['purity_non_noise_vs_route']:.4f} | {db['nmi_all_vs_route']:.4f} | Noise={db['noise_points']:,} ({db['noise_fraction']*100:.1f}%) |",
        "",
        "| Similarity Measure | Split | 5-NN Acc | 5-NN Macro F1 | Neighbor Agree | Mean Top-1 Sim |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for sp in ("validation", "test"):
        for skey, slbl in (("cosine_5nn", "Cosine (`BRPLSH`/L2)"), ("jaccard_5nn", "Jaccard (`MinHashLSH`)")):
            s = sim_ev[sp][skey]
            sv = s.get("mean_top1_cosine_sim", s.get("mean_top1_jaccard_sim"))
            md.append(f"| {slbl} | {sp} | {_fmt_pct_md(s['accuracy'])} | {_fmt_f1(s['macro_f1'])} | {s['mean_neighbor_label_agreement']:.4f} | {sv:.4f} |")

    md.extend([
        "",
        "## Section 12: Classification Evaluation (Balanced 3,000 Unseen Test & 120 Diagnostic)",
        "| Model | Val Acc | Val Macro F1 | Test Acc | Test Macro F1 | Direct F1 | Internet F1 | RAG F1 | OvR AUC | Diag |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for title, rec in [
        ("PySpark `MLP` (FFN+BPN)", em["MLP_FFN_BPN_PySpark"]),
        ("PySpark `NaiveBayes`", em["NaiveBayes_PySpark"]),
        ("`GA Bucket-Brigade` (Schema GA)", em["GA_BucketBrigade"]),
        ("PySpark `RandomForest`", em["RandomForest_PySpark"]),
        ("PySpark `DecisionTree`", em["DecisionTree_PySpark"]),
    ]:
        m = rec["metrics"]
        vm, tm, dm = m["validation"], m["test"], m["diagnostic"]
        pr = tm["per_route"]
        auc = f"{tm['ovr_roc_auc']:.4f}" if tm.get("ovr_roc_auc") is not None else "N/A"
        md.append(f"| {title} | {_fmt_pct_md(vm['accuracy'])} | {_fmt_f1(vm['macro_f1'])} | {_fmt_pct_md(tm['accuracy'])} | {_fmt_f1(tm['macro_f1'])} | {_fmt_f1(pr['direct']['f1'])} | {_fmt_f1(pr['internet']['f1'])} | {_fmt_f1(pr['rag']['f1'])} | {auc} | {round(dm['accuracy']*120)}/120 |")
    for mkey, mlbl in [
        ("MidSem_LinearSVC", "Mid-Sem `LinearSVC` (TF-IDF)"),
        ("MidSem_LogisticRegression", "Mid-Sem `LogisticRegression` (TF-IDF)"),
        ("MidSem_ComplementNB", "Mid-Sem `ComplementNB` (TF-IDF)"),
    ]:
        vm, tm = ms[mkey]["validation"], ms[mkey]["test"]
        pr = tm["per_route"]
        md.append(f"| {mlbl} | {_fmt_pct_md(vm['accuracy'])} | {_fmt_f1(vm['macro_f1'])} | {_fmt_pct_md(tm['accuracy'])} | {_fmt_f1(tm['macro_f1'])} | {_fmt_f1(pr['direct']['f1'])} | {_fmt_f1(pr['internet']['f1'])} | {_fmt_f1(pr['rag']['f1'])} | N/A | - |")

    md.extend([
        "",
        "## Section 13: Verification & Prediction Explanations",
        f"- Total PySpark `{endsem_manifest['spark_version']}` runtime: **{endsem_manifest['total_wall_seconds']}s** (`artifacts/endsem/evaluation/pyspark_run.log`).",
        f"- Screenshots: [spark_execution_screenshot.png](file://{(project / 'artifacts/endsem/evaluation/spark_execution_screenshot.png').as_posix()}), [prediction_explanations_screenshot.png](file://{(project / 'artifacts/endsem/evaluation/prediction_explanations_screenshot.png').as_posix()})",
        "",
    ])
    for idx, ex in enumerate(endsem_eval["prediction_explanations"], 1):
        md.append(f"### Case {idx}: `{ex['id']}` (`{ex['split']}`, true `{ex['true_route']}`)")
        md.append(f"- **Models:** MLP=`{ex['predictions']['MLP_FFN_BPN']}` ({_fmt_probs(ex['mlp_probabilities'])}), RF=`{ex['predictions']['RandomForest']}`, DT=`{ex['predictions']['DecisionTree']}`, GA=`{ex['predictions']['GA_BucketBrigade']}`")
        md.append(f"- **Rationale:** {_case_rationale(ex)}")
        md.append("")

    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")


def build_report(project: Path = PROJECT) -> None:
    rep_dir = project / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    midsem_pdf = rep_dir / "report.pdf"
    if not midsem_pdf.exists():
        raise FileNotFoundError(f"Expected mid-semester submission PDF at {midsem_pdf}")

    train_v1_audit = _load_json(project / "data/training/v1/audit.json")
    dev_v1_audit = _load_json(project / "data/development/v1/audit.json")
    endsem_manifest = _load_json(project / "artifacts/endsem/endsem_manifest.json")
    endsem_mining = _load_json(project / "artifacts/endsem/mining/mining_summary.json")
    endsem_cluster = _load_json(project / "artifacts/endsem/clustering/clustering_similarity_summary.json")
    endsem_eval = _load_json(project / "artifacts/endsem/evaluation/endsem_evaluation_summary.json")
    test_audit = _load_json(project / "data/testing/endsem/audit.json")

    mid_pages = len(pypdf.PdfReader(str(midsem_pdf)).pages)

    tex_src = _build_endsem_tex(
        mid_pages=mid_pages,
        dev_v1_audit=dev_v1_audit,
        endsem_manifest=endsem_manifest,
        endsem_mining=endsem_mining,
        endsem_cluster=endsem_cluster,
        endsem_eval=endsem_eval,
        test_audit=test_audit,
        train_v1_audit=train_v1_audit,
    )
    tex_path = rep_dir / "Query_Route_Mining_EndSem.tex"
    tex_path.write_text(tex_src, encoding="utf-8")

    tectonic_bin = _find_tectonic()
    subprocess.run(
        [tectonic_bin, tex_path.name],
        cwd=str(rep_dir),
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    endsem_pdf = rep_dir / "Query_Route_Mining_EndSem.pdf"
    final_pdf = rep_dir / "Query_Route_Mining_Final_Report.pdf"

    writer = pypdf.PdfWriter()
    writer.append(str(midsem_pdf))
    writer.append(str(endsem_pdf))
    with final_pdf.open("wb") as f:
        writer.write(f)
    endsem_pdf.unlink(missing_ok=True)
    stale_html = rep_dir / "Query_Route_Mining_Final_Report.html"
    stale_html.unlink(missing_ok=True)

    md_path = rep_dir / "Query_Route_Mining_Final_Report.md"
    _write_markdown_summary(
        md_path, project, train_v1_audit, dev_v1_audit,
        endsem_manifest, endsem_mining, endsem_cluster, endsem_eval,
    )
    total_pages = len(pypdf.PdfReader(str(final_pdf)).pages)
    print(f"Generated LaTeX-unified reports ({mid_pages} mid-sem + {total_pages - mid_pages} end-sem = {total_pages} pages):")
    print(f"  - {tex_path}")
    print(f"  - {final_pdf}")
    print(f"  - {md_path}")


if __name__ == "__main__":
    build_report()
