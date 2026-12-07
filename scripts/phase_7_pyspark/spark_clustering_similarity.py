"""Post-Midsem Clustering & Similarity Measures in PySpark: KMeans, BisectingKMeans, DBSCAN, Cosine & Jaccard LSH."""
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyspark.ml.clustering import BisectingKMeans, KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import BucketedRandomProjectionLSH, MinHashLSH
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from spark_utils import PROJECT, ROUTES


def cluster_purity(y_true: np.ndarray, clusters: np.ndarray) -> float:
    valid = clusters >= 0
    if not np.any(valid):
        return 0.0
    yt, cl = y_true[valid], clusters[valid]
    total = len(yt)
    correct = 0
    for cid in np.unique(cl):
        counts = np.bincount(yt[cl == cid])
        correct += int(np.max(counts))
    return float(correct / total)


def run_spark_exact_dbscan(spark, train_vecs: np.ndarray, eps: float = 0.42, min_pts: int = 12) -> tuple[np.ndarray, np.ndarray, dict]:
    """Exact distributed DBSCAN in PySpark RDDs over L2-normalized dense query vectors.

    Uses squared Euclidean distance on unit-normalized vectors: d^2 = 2 * (1 - cosine_sim).
    Each Spark partition computes exact pairwise distances for its chunk against broadcast matrix.
    """
    t0 = time.perf_counter()
    sc = spark.sparkContext
    X = train_vecs.astype(np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.maximum(norms, 1e-8)
    bc_X = sc.broadcast(X)
    n = X.shape[0]
    eps_sq = float(eps * eps)

    # Chunk indices into Spark RDD tasks to compute exact epsilon-neighborhood adjacency in parallel
    chunk_size = 512
    chunks = [(start, min(n, start + chunk_size)) for start in range(0, n, chunk_size)]

    def neighbor_lists(chunk_pair):
        start, end = chunk_pair
        mat = bc_X.value
        sub = mat[start:end]
        # d^2 = 2 - 2 * dot(sub, mat.T)
        dots = sub @ mat.T
        dists_sq = 2.0 - 2.0 * dots
        out = []
        for local_i in range(end - start):
            nbrs = np.flatnonzero(dists_sq[local_i] <= eps_sq).astype(np.int32)
            out.append((start + local_i, nbrs))
        return out

    adj_list = sc.parallelize(chunks, numSlices=8).flatMap(neighbor_lists).collect()
    bc_X.unpersist()

    adj = [None] * n
    for idx, nbrs in adj_list:
        adj[idx] = nbrs

    is_core = np.array([len(adj[i]) >= min_pts for i in range(n)], dtype=bool)
    labels = np.full(n, -1, dtype=int)
    cluster_id = 0

    for i in range(n):
        if not is_core[i] or labels[i] != -1:
            continue
        labels[i] = cluster_id
        queue = deque([i])
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                v = int(v)
                if labels[v] == -1:
                    labels[v] = cluster_id
                    if is_core[v]:
                        queue.append(v)
        cluster_id += 1

    elapsed = time.perf_counter() - t0
    core_indices = np.flatnonzero(is_core)
    info = {
        "eps": eps,
        "min_pts": min_pts,
        "wall_seconds": round(elapsed, 4),
        "clusters_found": int(cluster_id),
        "core_points": int(np.sum(is_core)),
        "border_points": int(np.sum((labels >= 0) & (~is_core))),
        "noise_points": int(np.sum(labels == -1)),
        "noise_fraction": round(float(np.mean(labels == -1)), 4),
    }
    return labels, core_indices, info


def assign_dbscan_to_split(train_vecs: np.ndarray, train_labels: np.ndarray, core_indices: np.ndarray, split_vecs: np.ndarray, eps: float) -> np.ndarray:
    """Assign unseen validation/test rows to nearest core point's DBSCAN cluster within eps, else -1 (noise)."""
    if len(core_indices) == 0:
        return np.full(len(split_vecs), -1, dtype=int)
    X_core = train_vecs[core_indices].astype(np.float32)
    X_core = X_core / np.maximum(np.linalg.norm(X_core, axis=1, keepdims=True), 1e-8)
    Q = split_vecs.astype(np.float32)
    Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-8)
    core_labels = train_labels[core_indices]

    assigned = np.full(len(Q), -1, dtype=int)
    min_dot = 1.0 - (eps * eps) / 2.0
    for start in range(0, len(Q), 1024):
        sub = Q[start:start + 1024]
        dots = sub @ X_core.T
        best_pos = np.argmax(dots, axis=1)
        best_val = dots[np.arange(len(sub)), best_pos]
        hit = best_val >= min_dot
        out = np.full(len(sub), -1, dtype=int)
        out[hit] = core_labels[best_pos[hit]]
        assigned[start:start + 1024] = out
    return assigned


def run_similarity_nn_spark(spark, transformed: dict, k_neighbors: int = 5) -> dict:
    """Evaluate Cosine (BRPLSH + exact L2 cosine) & Jaccard (MinHashLSH) similarity on validation & test."""
    t0 = time.perf_counter()
    train_df = transformed["train"]

    # 1. MinHashLSH on binary transaction items (Jaccard similarity)
    mh = MinHashLSH(inputCol="tx_vec", outputCol="mh_hashes", numHashTables=5, seed=17)
    mh_model = mh.fit(train_df.filter(F.size(F.col("tx_items")) > 0))

    # 2. BucketedRandomProjectionLSH on L2-normalized dense query vectors (Cosine / Euclidean)
    brp = BucketedRandomProjectionLSH(inputCol="dense_l2", outputCol="brp_hashes", bucketLength=0.6, numHashTables=5, seed=17)
    brp_model = brp.fit(train_df)

    # Exact Cosine top-K neighbor route agreement on validation and test (fast & exact via Spark-extracted dense_l2)
    tr_rows = train_df.orderBy("row_index").select("id", "prompt", "route", "label", vector_to_array("dense_l2").alias("vec"), "tx_items").collect()
    tr_vecs = np.asarray([r["vec"] for r in tr_rows], dtype=np.float32)
    tr_labels = np.asarray([r["label"] for r in tr_rows], dtype=int)
    tr_items = [set(r["tx_items"]) for r in tr_rows]

    # Build item -> train row index for fast exact Jaccard top-K alongside MinHashLSH demo
    item_inv = defaultdict(list)
    for idx, s in enumerate(tr_items):
        for it in s:
            item_inv[it].append(idx)

    # Demo Spark LSH approxNearestNeighbors on sample validation probe queries
    sample_probes = transformed["validation"].limit(3).collect()
    lsh_samples = []
    for p in sample_probes:
        cos_nn = brp_model.approxNearestNeighbors(train_df, p["dense_l2"], 3).select(
            "id", "route", "prompt", F.col("distCol").alias("euclid_dist")
        ).collect()
        jac_nn = mh_model.approxNearestNeighbors(train_df, p["tx_vec"], 3).select(
            "id", "route", "prompt", F.col("distCol").alias("jaccard_dist")
        ).collect()
        lsh_samples.append({
            "query_id": p["id"],
            "true_route": p["route"],
            "prompt": p["prompt"][:120],
            "spark_brp_cosine_neighbors": [
                {"id": r["id"], "route": r["route"], "cosine_sim": round(1.0 - (float(r["euclid_dist"]) ** 2) / 2.0, 4), "prompt": r["prompt"][:100]}
                for r in cos_nn
            ],
            "spark_minhash_jaccard_neighbors": [
                {"id": r["id"], "route": r["route"], "jaccard_sim": round(1.0 - float(r["jaccard_dist"]), 4), "prompt": r["prompt"][:100]}
                for r in jac_nn
            ],
        })

    nn_metrics = {}
    for split_name in ("validation", "test"):
        sp_rows = transformed[split_name].orderBy("row_index").select("id", "label", vector_to_array("dense_l2").alias("vec"), "tx_items").collect()
        Q = np.asarray([r["vec"] for r in sp_rows], dtype=np.float32)
        y_true = np.asarray([r["label"] for r in sp_rows], dtype=int)

        # Exact Cosine k-NN prediction & agreement
        cos_preds = []
        cos_agree = []
        mean_top1_cos = []
        for start in range(0, len(Q), 512):
            sub = Q[start:start + 512]
            sims = sub @ tr_vecs.T
            topk_idx = np.argpartition(-sims, k_neighbors, axis=1)[:, :k_neighbors]
            for row_i, idxs in enumerate(topk_idx):
                row_sims = sims[row_i, idxs]
                order = np.argsort(-row_sims)
                idxs = idxs[order]
                mean_top1_cos.append(float(row_sims[order[0]]))
                nbr_lbls = tr_labels[idxs]
                pred_lbl = int(np.bincount(nbr_lbls, minlength=3).argmax())
                cos_preds.append(pred_lbl)
                cos_agree.append(float(np.mean(nbr_lbls == y_true[start + row_i])))

        # Jaccard similarity k-NN on sample / full split via inverted candidate lookup
        jac_preds = []
        jac_agree = []
        mean_top1_jac = []
        for qi, r in enumerate(sp_rows):
            qset = set(r["tx_items"])
            cand_counts = Counter()
            for it in qset:
                for ti in item_inv.get(it, ()):
                    cand_counts[ti] += 1
            if not cand_counts:
                jac_preds.append(0)
                jac_agree.append(0.0)
                mean_top1_jac.append(0.0)
                continue
            # Top 60 overlap candidates -> exact Jaccard
            scored = []
            qlen = len(qset)
            for ti, inter in cand_counts.most_common(60):
                union = qlen + len(tr_items[ti]) - inter
                scored.append((inter / union if union else 0.0, ti))
            scored.sort(reverse=True)
            top = scored[:k_neighbors]
            mean_top1_jac.append(float(top[0][0]))
            nbr_lbls = [tr_labels[ti] for _, ti in top]
            pred_lbl = int(Counter(nbr_lbls).most_common(1)[0][0])
            jac_preds.append(pred_lbl)
            jac_agree.append(float(np.mean(np.asarray(nbr_lbls) == y_true[qi])))

        cos_preds = np.asarray(cos_preds)
        jac_preds = np.asarray(jac_preds)
        from spark_utils import compute_classification_metrics
        nn_metrics[split_name] = {
            "cosine_5nn": {
                **compute_classification_metrics(y_true, cos_preds),
                "mean_neighbor_label_agreement": round(float(np.mean(cos_agree)), 4),
                "mean_top1_cosine_sim": round(float(np.mean(mean_top1_cos)), 4),
            },
            "jaccard_5nn": {
                **compute_classification_metrics(y_true, jac_preds),
                "mean_neighbor_label_agreement": round(float(np.mean(jac_agree)), 4),
                "mean_top1_jaccard_sim": round(float(np.mean(mean_top1_jac)), 4),
            },
        }

    elapsed = time.perf_counter() - t0
    return {
        "wall_seconds": round(elapsed, 4),
        "k_neighbors": k_neighbors,
        "spark_lsh_probe_examples": lsh_samples,
        "nearest_neighbor_evaluation": nn_metrics,
    }


def run_clustering_similarity_stage(spark, transformed: dict, project: Path = PROJECT) -> tuple[dict, dict]:
    """Run KMeans, BisectingKMeans, DBSCAN, and Cosine/Jaccard Similarity in PySpark."""
    out_dir = project / "artifacts/endsem/clustering"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = transformed["train"].cache()
    val_df = transformed["validation"].cache()
    test_df = transformed["test"].cache()

    eval_euclid = ClusteringEvaluator(featuresCol="pca_l2", predictionCol="prediction", metricName="silhouette", distanceMeasure="squaredEuclidean")
    eval_cosine = ClusteringEvaluator(featuresCol="pca_l2", predictionCol="prediction", metricName="silhouette", distanceMeasure="cosine")

    y_train = np.asarray([r["label"] for r in train_df.orderBy("row_index").select("label").collect()], dtype=int)
    y_val = np.asarray([r["label"] for r in val_df.orderBy("row_index").select("label").collect()], dtype=int)

    clustering_results = {}
    cluster_assignments = {name: {} for name in ("train", "validation", "test", "diagnostic")}

    models_spec = [
        ("kmeans_k3", KMeans(k=3, featuresCol="pca_l2", predictionCol="prediction", distanceMeasure="cosine", seed=17, maxIter=40)),
        ("kmeans_k8", KMeans(k=8, featuresCol="pca_l2", predictionCol="prediction", distanceMeasure="cosine", seed=17, maxIter=40)),
        ("bisecting_kmeans_k3", BisectingKMeans(k=3, featuresCol="pca_l2", predictionCol="prediction", distanceMeasure="cosine", seed=17, maxIter=40)),
        ("bisecting_kmeans_k8", BisectingKMeans(k=8, featuresCol="pca_l2", predictionCol="prediction", distanceMeasure="cosine", seed=17, maxIter=40)),
    ]

    for name, est in models_spec:
        t0 = time.perf_counter()
        model = est.fit(train_df)
        fit_secs = time.perf_counter() - t0

        tr_pred_df = model.transform(train_df)
        va_pred_df = model.transform(val_df)
        te_pred_df = model.transform(test_df)
        dg_pred_df = model.transform(transformed["diagnostic"])

        sil_euclid = float(eval_euclid.evaluate(tr_pred_df))
        sil_cos = float(eval_cosine.evaluate(tr_pred_df))
        wssse = float(model.summary.trainingCost)

        c_tr = np.asarray([r["prediction"] for r in tr_pred_df.orderBy("row_index").select("prediction").collect()], dtype=int)
        c_va = np.asarray([r["prediction"] for r in va_pred_df.orderBy("row_index").select("prediction").collect()], dtype=int)
        c_te = np.asarray([r["prediction"] for r in te_pred_df.orderBy("row_index").select("prediction").collect()], dtype=int)
        c_dg = np.asarray([r["prediction"] for r in dg_pred_df.orderBy("row_index").select("prediction").collect()], dtype=int)

        cluster_assignments["train"][name] = c_tr
        cluster_assignments["validation"][name] = c_va
        cluster_assignments["test"][name] = c_te
        cluster_assignments["diagnostic"][name] = c_dg

        clustering_results[name] = {
            "algorithm": type(est).__name__,
            "k": int(est.getK()),
            "fit_seconds": round(fit_secs, 4),
            "wssse_training_cost": round(wssse, 4),
            "silhouette_squared_euclidean": round(sil_euclid, 4),
            "silhouette_cosine": round(sil_cos, 4),
            "train_purity_vs_route": round(cluster_purity(y_train, c_tr), 4),
            "train_nmi_vs_route": round(float(normalized_mutual_info_score(y_train, c_tr)), 4),
            "train_ari_vs_route": round(float(adjusted_rand_score(y_train, c_tr)), 4),
            "val_purity_vs_route": round(cluster_purity(y_val, c_va), 4),
            "cluster_sizes_train": {str(int(k)): int(v) for k, v in zip(*np.unique(c_tr, return_counts=True))},
        }
        print(f"Clustering {name}:", json.dumps({k: v for k, v in clustering_results[name].items() if k != "cluster_sizes_train"}))

    # DBSCAN in PySpark RDD over L2-normalized PCA subspace (prevents structural zero-padding chaining)
    X_tr = np.asarray([r["vec"] for r in train_df.orderBy("row_index").select(vector_to_array("pca_l2").alias("vec")).collect()], dtype=np.float32)
    X_va = np.asarray([r["vec"] for r in val_df.orderBy("row_index").select(vector_to_array("pca_l2").alias("vec")).collect()], dtype=np.float32)
    X_te = np.asarray([r["vec"] for r in test_df.orderBy("row_index").select(vector_to_array("pca_l2").alias("vec")).collect()], dtype=np.float32)
    X_dg = np.asarray([r["vec"] for r in transformed["diagnostic"].orderBy("row_index").select(vector_to_array("pca_l2").alias("vec")).collect()], dtype=np.float32)

    # Scan candidate eps on full Spark RDD to avoid single-linkage mega-cluster collapse and obtain positive Silhouette
    best_db = None
    for cand_eps in (0.70, 0.68, 0.66, 0.64, 0.62):
        db_tr_c, core_idx_c, db_info_c = run_spark_exact_dbscan(spark, X_tr, eps=cand_eps, min_pts=20)
        non_noise = db_tr_c >= 0
        if db_info_c["clusters_found"] < 5 or np.sum(non_noise) < 1000:
            continue
        counts = np.bincount(db_tr_c[non_noise])
        largest_share = float(np.max(counts) / np.sum(non_noise))
        from sklearn.metrics import silhouette_score
        rng_s = np.random.default_rng(17)
        s_idx = np.flatnonzero(non_noise)
        if len(s_idx) > 4000:
            s_idx = rng_s.choice(s_idx, size=4000, replace=False)
        sil_c = float(silhouette_score(X_tr[s_idx], db_tr_c[s_idx], metric="cosine")) if len(np.unique(db_tr_c[s_idx])) >= 2 else -1.0
        pur_c = cluster_purity(y_train, db_tr_c)
        # Prefer balanced multi-cluster density separation with moderate noise (10%-32%) and positive silhouette
        score = sil_c + 0.6 * pur_c - (0.8 if largest_share > 0.65 else 0.0) - (0.6 if db_info_c["noise_fraction"] > 0.34 else 0.0) - (0.15 if db_info_c["clusters_found"] > 35 else 0.0)
        if best_db is None or score > best_db[0]:
            best_db = (score, cand_eps, db_tr_c, core_idx_c, db_info_c)
    assert best_db is not None, "DBSCAN scan failed to find valid multi-cluster density partition"
    _, chosen_eps, db_tr, core_idx, db_info = best_db
    db_va = assign_dbscan_to_split(X_tr, db_tr, core_idx, X_va, eps=chosen_eps)
    db_te = assign_dbscan_to_split(X_tr, db_tr, core_idx, X_te, eps=chosen_eps)
    db_dg = assign_dbscan_to_split(X_tr, db_tr, core_idx, X_dg, eps=chosen_eps)

    cluster_assignments["train"]["dbscan"] = db_tr
    cluster_assignments["validation"]["dbscan"] = db_va
    cluster_assignments["test"]["dbscan"] = db_te
    cluster_assignments["diagnostic"]["dbscan"] = db_dg

    # Route breakdown inside DBSCAN noise vs clustered points
    noise_mask = db_tr == -1
    non_noise_mask = ~noise_mask
    db_sil = None
    if len(np.unique(db_tr[non_noise_mask])) >= 2:
        from sklearn.metrics import silhouette_score
        sample_idx = np.flatnonzero(non_noise_mask)
        if len(sample_idx) > 4000:
            rng = np.random.default_rng(17)
            sample_idx = rng.choice(sample_idx, size=4000, replace=False)
        db_sil = round(float(silhouette_score(X_tr[sample_idx], db_tr[sample_idx], metric="cosine")), 4)

    db_info.update({
        "silhouette_cosine_non_noise": db_sil,
        "purity_non_noise_vs_route": round(cluster_purity(y_train, db_tr), 4),
        "nmi_all_vs_route": round(float(normalized_mutual_info_score(y_train, db_tr)), 4),
        "noise_route_distribution": {ROUTES[i]: int(np.sum(y_train[noise_mask] == i)) for i in range(3)},
        "clustered_route_distribution": {ROUTES[i]: int(np.sum(y_train[non_noise_mask] == i)) for i in range(3)},
    })
    clustering_results["dbscan"] = db_info
    print("Clustering dbscan:", json.dumps(db_info))

    # 2D Visualization using first 2 PCA coordinates (from Spark PCA!)
    pca2_rows = train_df.orderBy("row_index").select(vector_to_array("pca_vec").alias("p")).collect()
    P2 = np.asarray([r["p"][:2] for r in pca2_rows], dtype=np.float32)
    rng = np.random.default_rng(17)
    vis_idx = rng.choice(len(P2), size=min(3500, len(P2)), replace=False)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=160)
    palette = ["#2563eb", "#f59e0b", "#10b981"]
    # Panel 1: Ground-truth Routes
    ax = axes[0, 0]
    for ri, rname in enumerate(ROUTES):
        m = y_train[vis_idx] == ri
        ax.scatter(P2[vis_idx][m, 0], P2[vis_idx][m, 1], s=10, alpha=0.55, color=palette[ri], label=rname)
    ax.set_title("Ground-Truth Query Routes (Spark PCA 2D)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(frameon=True, markerscale=2)

    # Panel 2: PySpark KMeans (k=3)
    ax = axes[0, 1]
    km3 = cluster_assignments["train"]["kmeans_k3"][vis_idx]
    for cid in sorted(np.unique(km3)):
        m = km3 == cid
        ax.scatter(P2[vis_idx][m, 0], P2[vis_idx][m, 1], s=10, alpha=0.55, label=f"Cluster {cid}")
    ax.set_title(f"PySpark K-Means (k=3, Cosine Silhouette={clustering_results['kmeans_k3']['silhouette_cosine']:.3f})")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(frameon=True, markerscale=2)

    # Panel 3: PySpark BisectingKMeans (k=8)
    ax = axes[1, 0]
    bkm8 = cluster_assignments["train"]["bisecting_kmeans_k8"][vis_idx]
    cmap8 = plt.cm.tab10(np.linspace(0, 1, 8))
    for cid in sorted(np.unique(bkm8)):
        m = bkm8 == cid
        ax.scatter(P2[vis_idx][m, 0], P2[vis_idx][m, 1], s=10, alpha=0.55, color=cmap8[cid % 8], label=f"C{cid}")
    ax.set_title(f"PySpark Bisecting K-Means (k=8, Purity={clustering_results['bisecting_kmeans_k8']['train_purity_vs_route']:.3f})")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(ncol=2, fontsize=8, frameon=True, markerscale=2)

    # Panel 4: Spark DBSCAN (Core/Border vs Noise)
    ax = axes[1, 1]
    db_v = db_tr[vis_idx]
    m_noise = db_v == -1
    ax.scatter(P2[vis_idx][m_noise, 0], P2[vis_idx][m_noise, 1], s=10, alpha=0.35, color="#94a3b8", label="Noise (-1)")
    top_db = [c for c, _ in Counter(db_v[~m_noise]).most_common(6)]
    for idx_c, cid in enumerate(top_db):
        m = db_v == cid
        ax.scatter(P2[vis_idx][m, 0], P2[vis_idx][m, 1], s=12, alpha=0.65, label=f"Dense C{cid}")
    ax.set_title(f"PySpark DBSCAN (eps={db_info['eps']:.3f}, {db_info['clusters_found']} clusters, {db_info['noise_fraction']*100:.1f}% noise)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(fontsize=8, frameon=True, markerscale=2)

    fig.tight_layout()
    fig.savefig(out_dir / "clusters_comparison.png", dpi=180)
    plt.close(fig)

    # Run Similarity Measures (Cosine BRPLSH + Jaccard MinHashLSH)
    sim_res = run_similarity_nn_spark(spark, transformed, k_neighbors=5)
    nn_ev = sim_res["nearest_neighbor_evaluation"]
    for sp in ("validation", "test"):
        c5 = nn_ev[sp]["cosine_5nn"]
        j5 = nn_ev[sp]["jaccard_5nn"]
        print(
            f"Similarity 5-NN ({sp}): Cosine Acc={c5['accuracy']:.4f} F1={c5['macro_f1']:.4f} | "
            f"Jaccard Acc={j5['accuracy']:.4f} F1={j5['macro_f1']:.4f}",
            flush=True,
        )

    summary = {
        "clustering": clustering_results,
        "similarity": sim_res,
    }
    (out_dir / "clustering_similarity_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    train_df.unpersist()
    val_df.unpersist()
    test_df.unpersist()
    return summary, cluster_assignments
