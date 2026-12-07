"""Shared PySpark session, DataFrame loaders, and leakage-free feature pipelines."""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    CountVectorizer,
    HashingTF,
    IDF,
    NGram,
    Normalizer,
    PCA,
    RegexTokenizer,
    StandardScaler,
    VectorAssembler,
)
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, DoubleType, IntegerType, StringType, StructField, StructType

PROJECT = Path(__file__).resolve().parents[2]
ROUTES = ("direct", "internet", "rag")
ROUTE_TO_IDX = {r: i for i, r in enumerate(ROUTES)}


def create_spark(app_name: str = "QueryRouteMining-EndSem", cores: int = 4) -> SparkSession:
    spark = (
        SparkSession.builder
        .master(f"local[{cores}]")
        .appName(app_name)
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def _read_csv_records(path: Path, split_name: str) -> list[tuple]:
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for idx, row in enumerate(csv.DictReader(handle)):
            rows.append((
                int(idx),
                row["id"],
                row["prompt"],
                row["user_context"],
                row["route"],
                int(ROUTE_TO_IDX[row["route"]]),
                split_name,
            ))
    return rows


def load_splits(spark: SparkSession, project: Path = PROJECT) -> dict:
    schema = StructType([
        StructField("row_index", IntegerType(), False),
        StructField("id", StringType(), False),
        StructField("prompt", StringType(), False),
        StructField("user_context", StringType(), False),
        StructField("route", StringType(), False),
        StructField("label", IntegerType(), False),
        StructField("split", StringType(), False),
    ])
    train_rows = _read_csv_records(project / "data/development/v1/train.csv", "train")
    val_rows = _read_csv_records(project / "data/development/v1/validation.csv", "validation")
    test_rows = _read_csv_records(project / "data/testing/endsem/test.csv", "test")

    diag_json = json.loads((project / "data/development/diagnostic-v1/examples.json").read_text(encoding="utf-8"))
    diag_rows = [
        (int(i), r["id"], r["prompt"], r["user_context"], r["route"], int(ROUTE_TO_IDX[r["route"]]), "diagnostic")
        for i, r in enumerate(diag_json)
    ]

    dfs = {
        "train": spark.createDataFrame(train_rows, schema=schema),
        "validation": spark.createDataFrame(val_rows, schema=schema),
        "test": spark.createDataFrame(test_rows, schema=schema),
        "diagnostic": spark.createDataFrame(diag_rows, schema=schema),
    }
    return dfs


def add_structural_columns(df):
    p_low = F.lower(F.coalesce(F.col("prompt"), F.lit("")))
    c_low = F.lower(F.coalesce(F.col("user_context"), F.lit("")))
    p_trim = F.trim(p_low)
    c_trim = F.trim(c_low)

    p_words = F.when(F.length(p_trim) == 0, 0).otherwise(F.size(F.split(p_trim, r"\s+")))
    c_words = F.when(F.length(c_trim) == 0, 0).otherwise(F.size(F.split(c_trim, r"\s+")))
    has_ctx = F.when(F.length(c_trim) > 0, 1.0).otherwise(0.0)
    has_qmark = F.when(p_low.contains("?"), 1.0).otherwise(0.0)
    has_year = F.when(p_low.rlike(r"\b(19\d\d|20[0-3]\d)\b"), 1.0).otherwise(0.0)
    has_doc = F.when(
        F.concat_ws(" ", p_low, c_low).rlike(
            r"\b(pdf|document|paper|excerpt|handbook|attached|stored|repository|report|manual|file|section|table)\b"
        ),
        1.0,
    ).otherwise(0.0)
    has_fresh = F.when(
        F.concat_ws(" ", p_low, c_low).rlike(
            r"\b(current|currently|latest|today|newest|recent|right now|price|weather|stock|official|verify|online|live|winner|standing|tariff|forecast|release|deadline|ranking|scorecard|archive|public records?)\b"
        ),
        1.0,
    ).otherwise(0.0)
    has_omission_cue = F.when(
        F.concat_ws(" ", p_low, c_low).rlike(
            r"(not supplied|not pasted|absent|omitted|separately stored|private corpus|shared drive|internal file|internal engineering|stored in|refer to|handbook.*\.pdf|prospectus.*\.pdf)"
        ),
        1.0,
    ).otherwise(0.0)
    has_supplied_marker = F.when(
        c_low.rlike(r"(text supplied|pasted|supplied note|table \(rows\)|transcript:|clauses:|excerpt from|university admissions bulletin:|subscription terms:)")
        | ((F.length(c_trim) > 0) & (c_words >= 45) & (has_omission_cue == 0.0))
        | ((F.length(c_trim) > 0) & p_low.rlike(r"\b(below|pasted|provided|given this)\b") & (has_omission_cue == 0.0)),
        1.0,
    ).otherwise(0.0)

    return (
        df.withColumn("p_text", F.concat(F.lit(" "), p_low))
        .withColumn("c_text", F.concat(F.lit(" "), c_low))
        .withColumn("prompt_chars", F.length(p_trim).cast("double"))
        .withColumn("context_chars", F.length(c_trim).cast("double"))
        .withColumn("prompt_words", p_words.cast("double"))
        .withColumn("context_words", c_words.cast("double"))
        .withColumn("has_context", has_ctx)
        .withColumn("has_question_mark", has_qmark)
        .withColumn("has_year_ref", has_year)
        .withColumn("has_doc_cue", has_doc)
        .withColumn("has_freshness_cue", has_fresh)
        .withColumn("has_omission_cue", has_omission_cue)
        .withColumn("has_supplied_marker", has_supplied_marker)
        .withColumn("ctx_prompt_ratio", (F.col("context_words") / (F.col("prompt_words") + F.lit(1.0))).cast("double"))
        .withColumn("log_context_words", F.log1p(F.col("context_words")))
        .withColumn("log_prompt_words", F.log1p(F.col("prompt_words")))
    )


STRUCTURAL_COLS = [
    "prompt_chars", "context_chars", "prompt_words", "context_words",
    "has_context", "has_question_mark", "has_year_ref", "has_doc_cue",
    "has_freshness_cue", "has_omission_cue", "has_supplied_marker",
    "ctx_prompt_ratio", "log_context_words", "log_prompt_words",
]

BINARY_STRUCTURAL_COLS = [
    "has_context", "has_question_mark", "has_year_ref", "has_doc_cue",
    "has_freshness_cue", "has_omission_cue", "has_supplied_marker",
]


def _make_transaction_udf(vocab_items: set[str]):
    token_re = re.compile(r"(?u)\b\w+(?:['’]\w+)*\b")

    def bin_name(count: int, bounds: tuple[int, ...]) -> str:
        if count == 0:
            return "0"
        lo = 1
        for hi in bounds:
            if count <= hi:
                return f"{lo}-{hi}"
            lo = hi + 1
        return f"{lo}+"

    def extract(prompt: str, context: str) -> list[str]:
        items = set()
        for field, raw in (("prompt", prompt or ""), ("user_context", context or "")):
            norm = unicodedata.normalize("NFKC", raw).replace("’", "'").replace("‘", "'").casefold()
            toks = token_re.findall(norm)
            if field == "prompt":
                p_len = len(toks)
            else:
                c_len = len(toks)
            for t in toks:
                cand = f"{field}:w1:{t}"
                if cand in vocab_items:
                    items.add(cand)
            for i in range(len(toks) - 1):
                cand = f"{field}:w2:{toks[i]} {toks[i+1]}"
                if cand in vocab_items:
                    items.add(cand)
        items.add("shape:context:" + ("present" if (context or "").strip() else "empty"))
        items.add("shape:prompt_words:" + bin_name(p_len, (5, 15, 40)))
        items.add("shape:context_words:" + bin_name(c_len, (25, 100, 300)))
        return sorted(items)

    return F.udf(extract, ArrayType(StringType()))


MINING_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "is", "are", "was", "were", "and", "or",
    "for", "on", "with", "as", "by", "at", "from", "that", "this", "it", "be", "been",
    "have", "has", "had", "do", "does", "did", "can", "will", "would", "could", "not", "using",
}


def add_mining_items_column(df):
    """Build clean mining/rule items column: non-stopword unigrams + shape:* + structural cue flags."""
    def _build_fn(arr, has_sup, has_om, has_fresh, has_doc):
        out = []
        for it in arr:
            if it.startswith("shape:"):
                out.append(it)
            elif ":w1:" in it:
                w = it.split(":w1:", 1)[1]
                if w not in MINING_STOPWORDS:
                    out.append(it)
        if has_sup and has_sup > 0.5:
            out.append("cue:supplied_evidence")
        if has_om and has_om > 0.5:
            out.append("cue:omission_ref")
        if has_fresh and has_fresh > 0.5:
            out.append("cue:freshness")
        if has_doc and has_doc > 0.5:
            out.append("cue:doc_ref")
        return out

    udf_fn = F.udf(_build_fn, ArrayType(StringType()))
    return df.withColumn(
        "tx_mining_items",
        udf_fn(
            F.col("tx_items"),
            F.col("has_supplied_marker"),
            F.col("has_omission_cue"),
            F.col("has_freshness_cue"),
            F.col("has_doc_cue"),
        ),
    )


def fit_spark_feature_pipeline(dfs: dict, project: Path = PROJECT, pca_dim: int = 80, vocab_size: int = 2000):
    """Fit PySpark tokenization, CountVectorizer, IDF, Normalizer, PCA, and Scaler on train ONLY."""
    tx_vocab_path = project / "artifacts/features/v1/transaction_vocabulary.json"
    tx_vocab = json.loads(tx_vocab_path.read_text(encoding="utf-8"))
    tx_udf = _make_transaction_udf(set(tx_vocab.keys()))

    prepared = {
        name: add_mining_items_column(
            add_structural_columns(df).withColumn("tx_items", tx_udf(F.col("prompt"), F.col("user_context")))
        )
        for name, df in dfs.items()
    }

    # Compute inverse-frequency balanced class weights strictly from training split
    tr_counts = {int(r["label"]): int(r["count"]) for r in prepared["train"].groupBy("label").count().collect()}
    n_tr_rows = sum(tr_counts.values())
    cls_weights = {lbl: float(n_tr_rows / (3.0 * cnt)) for lbl, cnt in tr_counts.items()}
    w_expr = (
        F.when(F.col("label") == 0, F.lit(cls_weights[0]))
        .when(F.col("label") == 1, F.lit(cls_weights[1]))
        .otherwise(F.lit(cls_weights[2]))
    )
    prepared["train"] = prepared["train"].withColumn("class_weight", w_expr)
    for name in ("validation", "test", "diagnostic"):
        prepared[name] = prepared[name].withColumn("class_weight", F.lit(1.0))

    p_tok = RegexTokenizer(inputCol="p_text", outputCol="p_tokens", pattern=r"[^a-z0-9_]+", minTokenLength=1)
    c_tok = RegexTokenizer(inputCol="c_text", outputCol="c_tokens", pattern=r"[^a-z0-9_]+", minTokenLength=1)
    p_bg = NGram(n=2, inputCol="p_tokens", outputCol="p_bigrams")
    c_bg = NGram(n=2, inputCol="c_tokens", outputCol="c_bigrams")

    # CountVectorizers for interpretable NaiveBayes / DecisionTree / LSH Jaccard
    p_cv = CountVectorizer(inputCol="p_tokens", outputCol="p_tf", vocabSize=vocab_size, minDF=5.0)
    c_cv = CountVectorizer(inputCol="c_tokens", outputCol="c_tf", vocabSize=vocab_size // 2, minDF=5.0)
    p_bg_cv = CountVectorizer(inputCol="p_bigrams", outputCol="p_bg_tf", vocabSize=vocab_size // 2, minDF=5.0)
    c_bg_cv = CountVectorizer(inputCol="c_bigrams", outputCol="c_bg_tf", vocabSize=vocab_size // 2, minDF=5.0)

    # Transaction item binary/count vector for MinHashLSH
    tx_cv = CountVectorizer(inputCol="tx_items", outputCol="tx_vec", vocabSize=4000, minDF=10.0, binary=True)

    # Clean non-negative TF-IDF + binary structural flags for PySpark Multinomial NaiveBayes
    nb_raw_asm = VectorAssembler(
        inputCols=["p_tf", "p_bg_tf", "c_tf", "c_bg_tf"],
        outputCol="nb_raw_counts",
    )
    nb_idf = IDF(inputCol="nb_raw_counts", outputCol="nb_tfidf", minDocFreq=3)
    nb_norm = Normalizer(inputCol="nb_tfidf", outputCol="nb_tfidf_l2", p=2.0)
    nb_asm = VectorAssembler(
        inputCols=["nb_tfidf_l2", *BINARY_STRUCTURAL_COLS],
        outputCol="nb_features",
    )

    # HashingTF -> IDF -> L2 Normalizer -> PCA for dense Clustering / MLP / RF / BRP-LSH
    p_hash = HashingTF(inputCol="p_tokens", outputCol="p_htf", numFeatures=768)
    c_hash = HashingTF(inputCol="c_tokens", outputCol="c_htf", numFeatures=512)
    h_asm = VectorAssembler(inputCols=["p_htf", "c_htf"], outputCol="raw_hash")
    h_idf = IDF(inputCol="raw_hash", outputCol="tfidf_hash", minDocFreq=3)
    h_norm = Normalizer(inputCol="tfidf_hash", outputCol="cosine_vec", p=2.0)
    pca = PCA(k=pca_dim, inputCol="cosine_vec", outputCol="pca_vec")
    pca_l2 = Normalizer(inputCol="pca_vec", outputCol="pca_l2", p=2.0)

    dense_asm = VectorAssembler(inputCols=["pca_vec", *STRUCTURAL_COLS], outputCol="dense_raw")
    dense_scaler = StandardScaler(inputCol="dense_raw", outputCol="dense_features", withStd=True, withMean=True)
    dense_l2 = Normalizer(inputCol="dense_features", outputCol="dense_l2", p=2.0)

    # Interpretable tree vector: prompt/context unigrams+bigrams + structural features
    tree_asm = VectorAssembler(inputCols=["p_tf", "p_bg_tf", "c_tf", "c_bg_tf", *STRUCTURAL_COLS], outputCol="tree_features")

    pipeline = Pipeline(stages=[
        p_tok, c_tok, p_bg, c_bg,
        p_cv, c_cv, p_bg_cv, c_bg_cv, tx_cv,
        nb_raw_asm, nb_idf, nb_norm, nb_asm,
        p_hash, c_hash, h_asm, h_idf, h_norm, pca, pca_l2,
        dense_asm, dense_scaler, dense_l2,
        tree_asm,
    ])

    model = pipeline.fit(prepared["train"])
    transformed = {name: model.transform(df) for name, df in prepared.items()}

    # Extract readable feature names for tree_features
    p_vocab = list(model.stages[4].vocabulary)
    c_vocab = list(model.stages[5].vocabulary)
    bg_vocab = list(model.stages[6].vocabulary)
    c_bg_vocab = list(model.stages[7].vocabulary)
    tx_model_vocab = list(model.stages[8].vocabulary)
    feature_names = (
        [f"prompt:w1:{w}" for w in p_vocab]
        + [f"prompt:w2:{w}" for w in bg_vocab]
        + [f"ctx:w1:{w}" for w in c_vocab]
        + [f"ctx:w2:{w}" for w in c_bg_vocab]
        + [f"struct:{c}" for c in STRUCTURAL_COLS]
    )
    meta = {
        "pca_dim": pca_dim,
        "prompt_vocab_size": len(p_vocab),
        "prompt_bigram_vocab_size": len(bg_vocab),
        "ctx_vocab_size": len(c_vocab),
        "ctx_bigram_vocab_size": len(c_bg_vocab),
        "tx_cv_vocab_size": len(tx_model_vocab),
        "total_tree_nb_features": len(feature_names),
        "dense_features_dim": pca_dim + len(STRUCTURAL_COLS),
        "feature_names": feature_names,
        "tx_cv_vocab": tx_model_vocab,
    }
    return model, transformed, meta


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict:
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    rep = classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=ROUTES, output_dict=True, zero_division=0)
    out = {
        "rows": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="weighted", zero_division=0)),
        "per_route": {
            r: {
                "precision": float(rep[r]["precision"]),
                "recall": float(rep[r]["recall"]),
                "f1": float(rep[r]["f1-score"]),
                "support": int(rep[r]["support"]),
            }
            for r in ROUTES
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }
    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=float)
        if y_prob.shape == (len(y_true), 3) and len(np.unique(y_true)) == 3:
            try:
                out["ovr_roc_auc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
            except ValueError:
                out["ovr_roc_auc"] = None
    return out
