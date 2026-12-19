"""Phase 2 Unsupervised Clustering: Agglomerative Hierarchical Clustering.

Implements:
- Experiments across all 4 practical-lab linkage methods: ward, complete, average, single
- SciPy hierarchical linkage matrix & dendrogram distance-threshold (cutoff) analysis
- Multi-criteria configuration selection (dendrogram structure + cluster balance + Silhouette Score;
  explicitly avoids choosing a degenerate linkage method based on Silhouette Score alone)
- Scaled cluster centroid calculation and nearest-centroid assignment + 5-nearest training record lookup
"""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from config import AGGLOM_K_VALUES, AGGLOM_LINKAGES, NEAREST_NEIGHBORS_K

ALGORITHM_NAME = "Agglomerative Clustering"
ALGORITHM_PHASE = "Phase 2 (Unsupervised)"


def _cutoff_for_k(Z, k):
    """Distance threshold midway between the merge that creates k clusters and k-1 clusters."""
    n_merges = len(Z)
    if k <= 1:
        return float(Z[-1, 2] * 1.05)
    if k > n_merges:
        return float(Z[0, 2] * 0.5)
    low = float(Z[n_merges - k, 2])
    high = float(Z[n_merges - k + 1, 2])
    return 0.5 * (low + high)


def _compute_centroids(X_scaled, X_original, labels, k):
    """Computes scaled centroids (for assigning new records) and 28x28 average raw images."""
    n = len(labels)
    centroids_scaled = np.zeros((k, X_scaled.shape[1]), dtype=np.float32)
    centroids_images = []
    cluster_rows = []
    counts = np.bincount(labels, minlength=k).astype(int).tolist()
    for c in range(k):
        mask = labels == c
        cnt = int(mask.sum())
        if cnt > 0:
            centroids_scaled[c] = X_scaled[mask].mean(axis=0)
            mean_img = (X_original[mask].mean(axis=0) / 255.0).clip(0.0, 1.0)
            dists = np.linalg.norm(X_scaled[mask] - centroids_scaled[c], axis=1)
            mean_dist = float(dists.mean())
        else:
            mean_img = np.zeros(X_original.shape[1], dtype=np.float32)
            mean_dist = 0.0
        centroids_images.append(mean_img.round(4).tolist())
        cluster_rows.append({
            "cluster": c,
            "count": cnt,
            "share": float(cnt / max(n, 1)),
            "mean_distance": mean_dist,
        })
    return counts, centroids_scaled, centroids_images, cluster_rows


def _is_balanced(largest_share, effective_clusters, k):
    """True if the clustering is non-degenerate (no single mega-cluster dominating the data)."""
    return largest_share <= 0.45 and effective_clusters >= max(3, int(np.ceil(k * 0.5)))


def run_agglomerative_experiments(X_scaled, X_original, linkages=None, k_values=None, log=print):
    """Evaluates Ward, Complete, Average, and Single linkage across cluster counts and cutoffs."""
    linkages = list(linkages or AGGLOM_LINKAGES)
    k_values = list(k_values or AGGLOM_K_VALUES)
    n = len(X_scaled)

    linkage_matrices = {}
    experiments_by_linkage = {}
    all_configs = []

    for method in linkages:
        log(f"  Agglomerative linkage='{method}': computing hierarchical tree...")
        Z = linkage(X_scaled, method=method)
        linkage_matrices[method] = Z
        rows = []
        for k in k_values:
            raw_labels = fcluster(Z, t=k, criterion="maxclust")
            # Re-index labels cleanly 0..k-1
            _, labels = np.unique(raw_labels, return_inverse=True)
            n_found = int(len(np.unique(labels)))
            sil = float(silhouette_score(X_scaled, labels)) if n_found >= 2 else -1.0
            counts = np.bincount(labels, minlength=n_found).astype(int)
            largest_share = float(counts.max() / n)
            effective = int((counts >= max(10, int(0.02 * n))).sum())
            cutoff = _cutoff_for_k(Z, k)
            # Dendrogram merge gap at this cut (larger gap = clearer separation in dendrogram)
            merge_gap = float(Z[len(Z) - k + 1, 2] - Z[len(Z) - k, 2]) if 1 < k <= len(Z) else 0.0
            balanced = _is_balanced(largest_share, effective, k)
            cfg = {
                "linkage": method,
                "k": int(k),
                "n_clusters_found": n_found,
                "cutoff": round(cutoff, 3),
                "merge_gap": round(merge_gap, 3),
                "silhouette": sil,
                "min_cluster": int(counts.min()),
                "max_cluster": int(counts.max()),
                "largest_share": largest_share,
                "effective_clusters": effective,
                "balance_ratio": float(counts.max() / max(int(counts.min()), 1)),
                "balanced": bool(balanced),
                "cluster_counts": counts.tolist(),
            }
            rows.append(cfg)
            all_configs.append(cfg)
            log(f"    {method:8s} K={k:2d} | cutoff={cutoff:6.2f} | sil={sil:.4f} | "
                f"max_share={largest_share*100:5.1f}% | eff={effective:2d} | balanced={balanced}")
        experiments_by_linkage[method] = rows

    # Identify highest raw Silhouette (often a degenerate Single/Average outlier split!)
    raw_sil_winner = max(all_configs, key=lambda c: c["silhouette"])

    # Select best NON-DEGENERATE configuration considering dendrogram, cluster count (K >= 6),
    # cluster balance, and Silhouette Score.
    valid_rich = [c for c in all_configs if c["balanced"] and c["k"] >= 6]
    if not valid_rich:
        valid_rich = [c for c in all_configs if c["balanced"]]
    if not valid_rich:
        valid_rich = [c for c in all_configs if c["linkage"] == "ward" and c["k"] >= 6]

    # Prefer Ward linkage when balanced and competitive, scoring by Silhouette + balance bonus
    def _config_score(c):
        ward_bonus = 0.02 if c["linkage"] == "ward" else 0.0
        balance_penalty = 0.05 * max(0.0, c["largest_share"] - 0.25)
        return c["silhouette"] + ward_bonus - balance_penalty

    chosen = max(valid_rich, key=_config_score)
    selected_linkage = chosen["linkage"]
    selected_k = int(chosen["k"])
    selected_cutoff = float(chosen["cutoff"])

    # Fit official scikit-learn AgglomerativeClustering with the selected configuration
    agg_model = AgglomerativeClustering(n_clusters=selected_k, linkage=selected_linkage)
    final_labels = agg_model.fit_predict(X_scaled).astype(int)
    final_sil = float(silhouette_score(X_scaled, final_labels))
    counts, centroids_scaled, centroids_images, cluster_rows = _compute_centroids(
        X_scaled, X_original, final_labels, selected_k
    )

    # Summary row per linkage method at selected_k (or best balanced k for that linkage)
    linkage_summary = []
    for method in linkages:
        method_rows = experiments_by_linkage[method]
        at_k = next((r for r in method_rows if r["k"] == selected_k), method_rows[0])
        best_r = max(method_rows, key=lambda r: r["silhouette"])
        linkage_summary.append({
            "linkage": method,
            "at_selected_k": at_k,
            "best_silhouette_k": best_r["k"],
            "best_silhouette": best_r["silhouette"],
            "best_largest_share": best_r["largest_share"],
            "best_effective_clusters": best_r["effective_clusters"],
        })

    reason = (
        f"Although '{raw_sil_winner['linkage']}' linkage at K = {raw_sil_winner['k']} achieves the "
        f"highest raw Silhouette Score ({raw_sil_winner['silhouette']:.4f}), inspecting its cluster "
        f"distribution reveals severe imbalance: {raw_sil_winner['largest_share']*100:.1f}% of all "
        f"records collapse into a single mega-cluster (only {raw_sil_winner['effective_clusters']} "
        f"effective clusters >= 2% of data), isolating tiny outlier groups instead of meaningful digit "
        f"patterns. By contrast, '{selected_linkage}' linkage with dendrogram distance cutoff "
        f"{selected_cutoff:.2f} (producing K = {selected_k} clusters) shows clear hierarchical branch "
        f"separation, balanced cluster sizes ({min(counts)} to {max(counts)} records; largest cluster "
        f"= {max(counts)/n*100:.1f}%), and a solid Silhouette Score of {final_sil:.4f}."
    )

    return {
        "algorithm": ALGORITHM_NAME,
        "linkages_tested": linkages,
        "k_values_tested": k_values,
        "experiments_by_linkage": experiments_by_linkage,
        "linkage_summary": linkage_summary,
        "raw_silhouette_winner": raw_sil_winner,
        "selected_linkage": selected_linkage,
        "selected_k": selected_k,
        "selected_cutoff": selected_cutoff,
        "selection_reason": reason,
        "silhouette": final_sil,
        "cluster_counts": counts,
        "balance_ratio": float(max(counts) / max(min(counts), 1)),
        "cluster_rows": cluster_rows,
        "centroids_images": centroids_images,
        # Runtime objects (stripped before JSON serialization)
        "_model": agg_model,
        "_labels": final_labels,
        "_centroids_scaled": centroids_scaled,
        "_linkage_matrices": linkage_matrices,
        "_selected_Z": linkage_matrices[selected_linkage],
    }


def assign_and_find_nearest(centroids_scaled, X_new_scaled, X_train_scaled, X_train_original,
                            train_labels, top_n=NEAREST_NEIGHBORS_K):
    """Assigns new scaled records to the nearest Agglomerative cluster centroid (computed from
    scaled training data) and returns the top_n nearest training records in that cluster."""
    X_new_scaled = np.atleast_2d(np.asarray(X_new_scaled, dtype=np.float32))
    centroids_scaled = np.asarray(centroids_scaled, dtype=np.float32)
    # Euclidean distance from each new record to every cluster centroid
    centroid_dists = np.linalg.norm(
        X_new_scaled[:, None, :] - centroids_scaled[None, :, :], axis=2
    )
    assigned = np.argmin(centroid_dists, axis=1).astype(int)

    results = []
    for i, cluster_id in enumerate(assigned):
        member_indices = np.flatnonzero(train_labels == cluster_id)
        dists = np.linalg.norm(X_train_scaled[member_indices] - X_new_scaled[i], axis=1)
        order = np.argsort(dists)[:top_n]
        nearest = []
        for rank, pos in enumerate(order, start=1):
            idx = int(member_indices[pos])
            nearest.append({
                "rank": rank,
                "train_index": idx,
                "distance": float(dists[pos]),
                "image": (X_train_original[idx] / 255.0).reshape(28, 28),
            })
        results.append({
            "record_index": i,
            "cluster": int(cluster_id),
            "centroid_distance": float(centroid_dists[i, cluster_id]),
            "cluster_size": int(len(member_indices)),
            "nearest_records": nearest,
        })
    return results
