"""Run the complete End-Semester PySpark data mining, clustering, classification, and explanation pipeline."""
import io
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spark_classifiers_explain import render_terminal_screenshot, run_classifiers_and_explain_stage
from spark_clustering_similarity import run_clustering_similarity_stage
from spark_pattern_mining import run_pattern_mining_stage
from spark_utils import PROJECT, create_spark, fit_spark_feature_pipeline, load_splits


class _TeeStdout(io.TextIOBase):
    def __init__(self, orig, log_handle):
        self._orig = orig
        self._log = log_handle

    def write(self, data):
        self._orig.write(data)
        self._log.write(data)
        return len(data)

    def flush(self):
        self._orig.flush()
        self._log.flush()


def main():
    eval_dir = PROJECT / "artifacts/endsem/evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    log_path = eval_dir / "pyspark_run.log"
    orig_stdout = sys.stdout
    log_handle = log_path.open("w", encoding="utf-8")
    sys.stdout = _TeeStdout(orig_stdout, log_handle)

    started = time.perf_counter()
    spark = create_spark(app_name="QueryRouteMining-EndSem-PySpark", cores=4)
    try:
        print("=== Stage 1: Loading splits into PySpark DataFrames ===", flush=True)
        dfs = load_splits(spark, PROJECT)
        for name, df in dfs.items():
            print(f"  {name}: {df.count():,} rows", flush=True)

        print("=== Stage 2: Fitting PySpark Feature & Transaction Pipeline (train only) ===", flush=True)
        _, transformed, feat_meta = fit_spark_feature_pipeline(dfs, PROJECT, pca_dim=80, vocab_size=1200)
        print("  Feature dims:", {k: v for k, v in feat_meta.items() if k not in {"feature_names", "tx_cv_vocab"}}, flush=True)

        print("=== Stage 3: Post-Midsem Pattern Mining (PySpark FPGrowth, DIC, CFI/A-Close, MFI/Pincer-Search) ===", flush=True)
        mining_summary = run_pattern_mining_stage(spark, transformed, PROJECT)

        print("=== Stage 4: Clustering (KMeans, BisectingKMeans, DBSCAN) & Similarity (Cosine, Jaccard LSH) ===", flush=True)
        cluster_summary, cluster_assignments = run_clustering_similarity_stage(spark, transformed, PROJECT)

        print("=== Stage 5: Classification (DecisionTree, RandomForest, NaiveBayes, MLP FFN/BPN, GA Bucket-Brigade) & Explanations ===", flush=True)
        eval_summary = run_classifiers_and_explain_stage(
            spark, transformed, feat_meta, mining_summary, cluster_assignments, PROJECT
        )

        total_secs = round(time.perf_counter() - started, 3)
        manifest = {
            "spark_version": spark.version,
            "total_wall_seconds": total_secs,
            "feature_metadata": {k: v for k, v in feat_meta.items() if k not in {"feature_names", "tx_cv_vocab"}},
            "artifacts": {
                "mining_summary": "artifacts/endsem/mining/mining_summary.json",
                "clustering_summary": "artifacts/endsem/clustering/clustering_similarity_summary.json",
                "clustering_plot": "artifacts/endsem/clustering/clusters_comparison.png",
                "evaluation_summary": "artifacts/endsem/evaluation/endsem_evaluation_summary.json",
                "comparison_plot": "artifacts/endsem/evaluation/model_comparison.png",
                "confusion_matrices": "artifacts/endsem/evaluation/confusion_matrices.png",
                "ga_fitness_curve": "artifacts/endsem/evaluation/ga_fitness_curve.png",
                "explanations_screenshot": "artifacts/endsem/evaluation/prediction_explanations_screenshot.png",
                "execution_screenshot": "artifacts/endsem/evaluation/spark_execution_screenshot.png",
                "execution_log": "artifacts/endsem/evaluation/pyspark_run.log",
            },
        }
        out_dir = PROJECT / "artifacts/endsem"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "endsem_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"=== End-Semester PySpark pipeline complete in {total_secs}s ===", flush=True)
    finally:
        spark.stop()
        sys.stdout = orig_stdout
        log_handle.close()

    render_terminal_screenshot(
        log_path,
        eval_dir / "spark_execution_screenshot.png",
        cmd_line="python3 -B scripts/phase_7_pyspark/run_endsem_pipeline.py",
    )


if __name__ == "__main__":
    main()
