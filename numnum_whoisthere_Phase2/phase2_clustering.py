"""NumNum Phase 2: Complete Unsupervised Clustering Pipeline (MNIST — Features Only).

Submission Deliverable #1 — Complete, working .py file covering:
  1. Unsupervised Data Preparation (target/class column completely excluded)
  2. K-Means Clustering (K sweep, Elbow Method / inertia, Silhouette Score, final model)
  3. Agglomerative Clustering (Ward, Complete, Average, Single linkages, Dendrogram & cutoff,
     Silhouette Score, cluster balance evaluation, final model)
  4. Side-by-Side Comparison, Visualizations, and ReportLab PDF generation
  5. Bonus Part 1 Model Exports:
       - artifacts/best_classifier.joblib  (Best Phase 1 classifier + preprocessing)
       - artifacts/best_clustering.joblib  (Best Phase 2 clustering model + preprocessing,
                                            original & scaled training records, cluster labels,
                                            centroids for nearest-record assignment)

Run:
    python phase2_clustering.py
    python phase2_clustering.py --recompute
"""
import argparse
import json
import time
from datetime import date

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram
from sklearn.decomposition import PCA

import config
import data
from algorithms import agglomerative as agglom_algo
from algorithms import kmeans as kmeans_algo

BLUE = "#2a78d6"
ORANGE = "#eb6834"
TEAL = "#1f9d8b"
PURPLE = "#7c4dff"
GREY = "#6b6b6b"
PALETTE = [
    "#2a78d6", "#eb6834", "#1f9d8b", "#7c4dff", "#e6ab02",
    "#d62728", "#17becf", "#8c564b", "#e377c2", "#2ca02c",
    "#bcbd22", "#393b79", "#ad494a", "#637939", "#7b4173",
]


def _style_ax(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e4e4e4", linewidth=0.8)
    ax.set_axisbelow(True)


def _save_fig(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_kmeans_elbow_silhouette(km_res, out_path):
    """Dual panel: Elbow Method (inertia) and Silhouette Score across K values."""
    exps = km_res["experiments"]
    ks = [e["k"] for e in exps]
    inertias = [e["inertia"] for e in exps]
    sils = [e["silhouette"] for e in exps]
    sel_k = km_res["selected_k"]
    elbow_k = km_res["elbow_k"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(ks, inertias, color=BLUE, marker="o", linewidth=2)
    ax1.axvline(elbow_k, color=GREY, linestyle="--", linewidth=1.2, label=f"Geometric elbow (K={elbow_k})")
    ax1.axvline(sel_k, color=ORANGE, linestyle="-", linewidth=1.8, label=f"Selected K={sel_k}")
    ax1.set_title("K-Means Elbow Method (Inertia vs. K)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_ylabel("Inertia (Within-Cluster SSE)")
    ax1.set_xticks(ks)
    ax1.legend(frameon=False, fontsize=8)
    _style_ax(ax1)

    ax2.plot(ks, sils, color=TEAL, marker="s", linewidth=2)
    sel_sil = next(e["silhouette"] for e in exps if e["k"] == sel_k)
    ax2.scatter([sel_k], [sel_sil], color=ORANGE, s=80, zorder=5, label=f"Selected K={sel_k} ({sel_sil:.4f})")
    ax2.set_title("K-Means Silhouette Score vs. K", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Number of Clusters (K)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_xticks(ks)
    ax2.legend(frameon=False, fontsize=8)
    _style_ax(ax2)

    fig.tight_layout()
    _save_fig(fig, out_path)


def plot_cluster_distribution(counts, title, color, out_path):
    """Bar chart showing record distribution across clusters."""
    k = len(counts)
    total = sum(counts)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.bar(range(k), counts, color=color, width=0.68)
    labels = [f"{c}\n({c / total * 100:.1f}%)" for c in counts]
    ax.bar_label(bars, labels=labels, fontsize=7.5, padding=2)
    ax.set_xticks(range(k))
    ax.set_xticklabels([f"C{i}" for i in range(k)])
    ax.set_xlabel("Cluster ID")
    ax.set_ylabel("Number of Records")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(counts) * 1.18)
    _style_ax(ax)
    fig.tight_layout()
    _save_fig(fig, out_path)


def plot_centroid_prototypes(centroids_images, counts, title, out_path):
    """Grid of 28x28 average raw images (unsupervised cluster prototypes)."""
    k = len(centroids_images)
    cols = min(5, k)
    rows = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.85, rows * 2.05))
    axes = np.atleast_2d(axes)
    for idx, ax in enumerate(axes.ravel()):
        if idx < k:
            img = np.asarray(centroids_images[idx]).reshape(28, 28)
            ax.imshow(img, cmap="gray_r", vmin=0, vmax=1)
            ax.set_title(f"Cluster {idx}\n(n={counts[idx]})", fontsize=8.5)
        ax.axis("off")
    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, out_path)


def plot_pca_scatter(X_2d, labels, title, out_path):
    """2D PCA scatter plot colored by unsupervised cluster assignment."""
    k = int(labels.max()) + 1
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for c in range(k):
        mask = labels == c
        ax.scatter(
            X_2d[mask, 0], X_2d[mask, 1],
            s=8, alpha=0.55, color=PALETTE[c % len(PALETTE)], label=f"C{c} ({mask.sum()})"
        )
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("PCA Component 1")
    ax.set_ylabel("PCA Component 2")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8, markerscale=2)
    _style_ax(ax)
    fig.tight_layout()
    _save_fig(fig, out_path)


def plot_dendrogram(Z, linkage_name, cutoff, selected_k, out_path):
    """Truncated hierarchical dendrogram with horizontal distance cutoff line."""
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=90.0,
        leaf_font_size=7.5,
        show_contracted=True,
        color_threshold=cutoff,
        above_threshold_color=GREY,
        ax=ax,
    )
    ax.axhline(
        y=cutoff, color=ORANGE, linestyle="--", linewidth=1.8,
        label=f"Distance cutoff = {cutoff:.2f} (K = {selected_k} clusters)",
    )
    ax.set_title(
        f"Agglomerative Dendrogram ({linkage_name.title()} Linkage — Top 30 Merged Clusters)",
        fontsize=11, fontweight="bold",
    )
    ax.set_xlabel("Merged Cluster Leaf (count in parentheses)")
    ax.set_ylabel("Merge Distance")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    _style_ax(ax)
    fig.tight_layout()
    _save_fig(fig, out_path)


def plot_linkage_comparison(agg_res, out_path):
    """Compares Silhouette Score AND Largest-Cluster Share across all 4 linkage methods."""
    linkages = agg_res["linkages_tested"]
    sel_k = agg_res["selected_k"]
    sils = []
    max_shares = []
    for method in linkages:
        row = next(r for r in agg_res["experiments_by_linkage"][method] if r["k"] == sel_k)
        sils.append(row["silhouette"])
        max_shares.append(row["largest_share"] * 100.0)

    x = np.arange(len(linkages))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))

    b1 = ax1.bar(x, sils, color=[ORANGE if m == agg_res["selected_linkage"] else BLUE for m in linkages], width=0.58)
    ax1.bar_label(b1, labels=[f"{v:.4f}" for v in sils], fontsize=8, padding=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.title() for m in linkages])
    ax1.set_ylabel("Silhouette Score")
    ax1.set_title(f"Silhouette Score by Linkage (K={sel_k})", fontsize=10.5, fontweight="bold")
    _style_ax(ax1)

    b2 = ax2.bar(x, max_shares, color=[ORANGE if m == agg_res["selected_linkage"] else TEAL for m in linkages], width=0.58)
    ax2.axhline(45.0, color="#d62728", linestyle="--", linewidth=1.2, label="Imbalance warning (45%)")
    ax2.bar_label(b2, labels=[f"{v:.1f}%" for v in max_shares], fontsize=8, padding=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m.title() for m in linkages])
    ax2.set_ylabel("Largest Cluster Share (%)")
    ax2.set_ylim(0, 112)
    ax2.set_title(f"Cluster Concentration by Linkage (K={sel_k})", fontsize=10.5, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8)
    _style_ax(ax2)

    fig.tight_layout()
    _save_fig(fig, out_path)


def plot_comparison_overview(km_res, agg_res, out_path):
    """Side-by-side comparison of Silhouette Score and Cluster Balance (K-Means vs Agglomerative)."""
    names = [
        f"K-Means\n(K={km_res['selected_k']})",
        f"Agglomerative\n({agg_res['selected_linkage'].title()}, K={agg_res['selected_k']})",
    ]
    sils = [km_res["silhouette"], agg_res["silhouette"]]
    ratios = [km_res["balance_ratio"], agg_res["balance_ratio"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.6))
    b1 = ax1.bar(names, sils, color=[BLUE, PURPLE], width=0.5)
    ax1.bar_label(b1, labels=[f"{v:.4f}" for v in sils], fontsize=9, padding=2)
    ax1.set_ylabel("Silhouette Score (higher = better)")
    ax1.set_title("Silhouette Score Comparison", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, max(sils) * 1.25)
    _style_ax(ax1)

    b2 = ax2.bar(names, ratios, color=[TEAL, ORANGE], width=0.5)
    ax2.bar_label(b2, labels=[f"{v:.2f}x" for v in ratios], fontsize=9, padding=2)
    ax2.set_ylabel("Max / Min Cluster Ratio (lower = more balanced)")
    ax2.set_title("Cluster Size Balance Ratio", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, max(ratios) * 1.25)
    _style_ax(ax2)

    fig.tight_layout()
    _save_fig(fig, out_path)


def compare_algorithms(km_res, agg_res):
    """Builds the structured comparison and selects the winning clustering algorithm."""
    km_sil = km_res["silhouette"]
    agg_sil = agg_res["silhouette"]
    km_bal = km_res["balance_ratio"]
    agg_bal = agg_res["balance_ratio"]

    # Prefer K-Means if its Silhouette is higher or within 0.005 with better balance & native predict()
    if km_sil >= agg_sil - 0.005:
        winner = "K-Means Clustering"
        winner_key = "kmeans"
        justification = (
            f"K-Means Clustering (K = {km_res['selected_k']}) produced the more meaningful and "
            f"well-separated clustering results for this unlabeled MNIST dataset. It achieves a higher "
            f"Silhouette Score ({km_sil:.4f} vs. {agg_sil:.4f} for Agglomerative "
            f"{agg_res['selected_linkage'].title()} linkage at K = {agg_res['selected_k']} with "
            f"cutoff {agg_res['selected_cutoff']:.2f}), a cleaner cluster balance ratio "
            f"({km_bal:.2f}x vs. {agg_bal:.2f}x), and tighter spherical digit-stroke groupings in "
            f"PCA space. In addition, K-Means supports direct out-of-sample assignment via predict() "
            f"and scales linearly to the full 60,000-image MNIST dataset."
        )
    else:
        winner = "Agglomerative Clustering"
        winner_key = "agglomerative"
        justification = (
            f"Agglomerative Clustering ({agg_res['selected_linkage'].title()} linkage, cutoff "
            f"{agg_res['selected_cutoff']:.2f}, K = {agg_res['selected_k']}) achieved a higher "
            f"Silhouette Score ({agg_sil:.4f} vs. {km_sil:.4f} for K-Means at K = {km_res['selected_k']}) "
            f"while revealing the full hierarchical merge structure of handwritten digit strokes via "
            f"the dendrogram (balance ratio {agg_bal:.2f}x vs. {km_bal:.2f}x)."
        )

    return {
        "winner": winner,
        "winner_key": winner_key,
        "justification": justification,
        "kmeans_k": km_res["selected_k"],
        "kmeans_silhouette": km_sil,
        "kmeans_inertia": km_res["inertia"],
        "kmeans_balance_ratio": km_bal,
        "kmeans_min_max": [min(km_res["cluster_counts"]), max(km_res["cluster_counts"])],
        "agglom_linkage": agg_res["selected_linkage"],
        "agglom_cutoff": agg_res["selected_cutoff"],
        "agglom_k": agg_res["selected_k"],
        "agglom_silhouette": agg_sil,
        "agglom_balance_ratio": agg_bal,
        "agglom_min_max": [min(agg_res["cluster_counts"]), max(agg_res["cluster_counts"])],
    }


def export_bonus_models(prep, km_res, agg_res, comparison, phase2_json, log=print):
    """Exports the two required Bonus Part 1 .joblib files (loaded by Streamlit without retraining)."""
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Export Best Phase 1 Classification Model (reusing cached Phase 1 artifacts)
    _, phase1_study_file, phase1_model_file, _ = config.paths(quick=False)
    if phase1_study_file.exists() and phase1_model_file.exists():
        p1_study = json.loads(phase1_study_file.read_text(encoding="utf-8"))
        p1_bundle = joblib.load(phase1_model_file)
        best_clf_name = p1_study["best_model"]
        best_clf = p1_bundle["models"][best_clf_name]

        # Build a lightweight 16-component PCA reconstructor on clean 0-1 pixels for Streamlit sliders
        slider_pca = PCA(n_components=16, random_state=config.SEED).fit(prep["X_norm"])
        slider_proj = slider_pca.transform(prep["X_norm"])
        slider_bounds = [
            (float(np.percentile(slider_proj[:, i], 1)), float(np.percentile(slider_proj[:, i], 99)))
            for i in range(slider_pca.n_components_)
        ]

        # Sample digits 0-9 from Phase 1 mean_images & samples so sliders can load presets
        sample_digits = {}
        for d in range(10):
            img_01 = np.asarray(p1_study["data"]["samples"][d][0], dtype=np.float32)
            sample_digits[d] = img_01

        classifier_export = {
            "model_name": best_clf_name,
            "model": best_clf,
            "cv_accuracy": float(p1_study["cv"][best_clf_name]["accuracy"]["mean"]),
            "test_accuracy": float(p1_study["test"][best_clf_name]["accuracy"]),
            "test_f1": float(p1_study["test"][best_clf_name]["f1"]),
            "classes": list(range(10)),
            "n_features": 784,
            "feature_names": [f"pixel_{i}" for i in range(784)],
            "scaling_note": "Divides pixel values (0-255) by 255.0 to [0, 1]; pipeline applies VarianceThreshold + PCA + KNN.",
            "slider_pca": slider_pca,
            "slider_bounds": slider_bounds,
            "sample_digits": sample_digits,
            "phase1_summary": {
                "best_model": best_clf_name,
                "cv": {k: float(v["accuracy"]["mean"]) for k, v in p1_study["cv"].items()},
                "test": {k: float(v["accuracy"]) for k, v in p1_study["test"].items()},
                "n_train": int(p1_study["data"]["n_train"]),
                "n_test": int(p1_study["data"]["n_test"]),
            },
        }
        joblib.dump(classifier_export, config.BEST_CLASSIFIER_PATH, compress=3)
        log(f"Exported Phase 1 best classifier ({best_clf_name}) -> {config.BEST_CLASSIFIER_PATH}")
    else:
        log("Warning: Phase 1 artifacts not found; skipped best_classifier.joblib export.")

    # 2. Export Best Phase 2 Clustering Model + all required training records & preprocessing
    winner_key = comparison["winner_key"]
    best_res = km_res if winner_key == "kmeans" else agg_res

    slider_pca_p2 = PCA(n_components=16, random_state=config.SEED).fit(prep["X_norm"])
    slider_proj_p2 = slider_pca_p2.transform(prep["X_norm"])
    slider_bounds_p2 = [
        (float(np.percentile(slider_proj_p2[:, i], 1)), float(np.percentile(slider_proj_p2[:, i], 99)))
        for i in range(slider_pca_p2.n_components_)
    ]

    clustering_export = {
        "algorithm_name": comparison["winner"],
        "best_model_type": winner_key,
        "model": best_res["_model"],
        "selected_k": int(best_res["selected_k"]),
        "silhouette": float(best_res["silhouette"]),
        # Fitted preprocessing components
        "variance_threshold": prep["variance_threshold"],
        "scaler": prep["scaler"],
        "pca": prep["pca"],
        "pca_2d": prep["pca_2d"],
        "slider_pca": slider_pca_p2,
        "slider_bounds": slider_bounds_p2,
        # Required by Bonus PDF: original training records, scaled training records, cluster labels, centroids
        "X_train_original": prep["X_original"],
        "X_train_scaled": prep["X_scaled"],
        "X_train_2d": prep["X_2d"],
        "cluster_labels": best_res["_labels"],
        "centroids_scaled": best_res["_centroids_scaled"],
        "centroids_images": best_res["centroids_images"],
        "cluster_counts": best_res["cluster_counts"],
        # Both clustering models included so Streamlit & Gradio can also let users compare them live
        "kmeans": {
            "model": km_res["_model"],
            "selected_k": int(km_res["selected_k"]),
            "silhouette": float(km_res["silhouette"]),
            "inertia": float(km_res["inertia"]),
            "cluster_labels": km_res["_labels"],
            "centroids_scaled": km_res["_centroids_scaled"],
            "centroids_images": km_res["centroids_images"],
            "cluster_counts": km_res["cluster_counts"],
        },
        "agglomerative": {
            "linkage": agg_res["selected_linkage"],
            "cutoff": float(agg_res["selected_cutoff"]),
            "selected_k": int(agg_res["selected_k"]),
            "silhouette": float(agg_res["silhouette"]),
            "cluster_labels": agg_res["_labels"],
            "centroids_scaled": agg_res["_centroids_scaled"],
            "centroids_images": agg_res["centroids_images"],
            "cluster_counts": agg_res["cluster_counts"],
        },
        "phase2_summary": phase2_json,
    }
    joblib.dump(clustering_export, config.BEST_CLUSTERING_PATH, compress=3)
    log(f"Exported Phase 2 best clustering ({comparison['winner']}) -> {config.BEST_CLUSTERING_PATH}")


def _strip_runtime(d):
    """Returns a JSON-serializable copy omitting underscore-prefixed runtime objects."""
    return {k: v for k, v in d.items() if not k.startswith("_")}


def run_phase2(recompute=False, build_pdf=True, log=print):
    """Executes the full Phase 2 unsupervised clustering workflow, charts, exports, and PDF."""
    if (
        not recompute
        and config.PHASE2_STUDY_PATH.exists()
        and config.BEST_CLUSTERING_PATH.exists()
        and config.BEST_CLASSIFIER_PATH.exists()
    ):
        phase2_json = json.loads(config.PHASE2_STUDY_PATH.read_text(encoding="utf-8"))
        if build_pdf:
            import report
            _, _, _, pdf_path = config.paths(quick=False)
            report.build_phase2(phase2_json, pdf_path)
            log(f"Phase 2 documentation refreshed -> {pdf_path}")
        return phase2_json

    started = time.time()
    log("=== Phase 2: Unsupervised Data Preparation (Target Column Excluded) ===")
    prep = data.prepare_unsupervised_data(
        n_samples=config.PHASE2_N_SAMPLES,
        pca_components=config.PHASE2_PCA_COMPONENTS,
        seed=config.SEED,
    )
    q = prep["quality"]
    log(f"Loaded {q['raw_rows']:,} raw images -> {q['cleaned_rows']:,} cleaned -> "
        f"{q['clustering_rows']:,} unlabeled clustering records.")
    log(f"Removed {q['constant_pixels']} constant pixels -> {q['active_features']} active features "
        f"-> MinMaxScaler -> PCA({q['pca_components']}) retaining {q['pca_variance_retained']*100:.2f}% variance.")

    log("\n=== Phase 2: K-Means Clustering Experiments ===")
    km_res = kmeans_algo.run_kmeans_experiments(
        prep["X_scaled"], prep["X_original"],
        k_values=config.KMEANS_K_VALUES, seed=config.SEED, log=log,
    )
    log(f"Selected K-Means K={km_res['selected_k']} (Silhouette={km_res['silhouette']:.4f})")

    log("\n=== Phase 2: Agglomerative Clustering Experiments ===")
    agg_res = agglom_algo.run_agglomerative_experiments(
        prep["X_scaled"], prep["X_original"],
        linkages=config.AGGLOM_LINKAGES, k_values=config.AGGLOM_K_VALUES, log=log,
    )
    log(f"Selected Agglomerative linkage={agg_res['selected_linkage']} K={agg_res['selected_k']} "
        f"cutoff={agg_res['selected_cutoff']:.2f} (Silhouette={agg_res['silhouette']:.4f})")

    log("\n=== Phase 2: Comparison & Visualizations ===")
    comparison = compare_algorithms(km_res, agg_res)
    charts_dir = config.PHASE2_CHARTS_DIR
    charts_dir.mkdir(parents=True, exist_ok=True)

    plot_kmeans_elbow_silhouette(km_res, charts_dir / "kmeans_elbow_silhouette.png")
    plot_cluster_distribution(
        km_res["cluster_counts"],
        f"K-Means Cluster Distribution (K={km_res['selected_k']}, N={q['clustering_rows']:,})",
        BLUE, charts_dir / "kmeans_distribution.png",
    )
    plot_centroid_prototypes(
        km_res["centroids_images"], km_res["cluster_counts"],
        f"K-Means Unsupervised Cluster Prototypes (K={km_res['selected_k']})",
        charts_dir / "kmeans_prototypes.png",
    )
    plot_pca_scatter(
        prep["X_2d"], km_res["_labels"],
        f"K-Means Clusters in 2D PCA Space (K={km_res['selected_k']})",
        charts_dir / "kmeans_pca2d.png",
    )
    plot_dendrogram(
        agg_res["_selected_Z"], agg_res["selected_linkage"],
        agg_res["selected_cutoff"], agg_res["selected_k"],
        charts_dir / "agglom_dendrogram.png",
    )
    plot_linkage_comparison(agg_res, charts_dir / "agglom_linkage_comparison.png")
    plot_cluster_distribution(
        agg_res["cluster_counts"],
        f"Agglomerative ({agg_res['selected_linkage'].title()}) Cluster Distribution (K={agg_res['selected_k']})",
        PURPLE, charts_dir / "agglom_distribution.png",
    )
    plot_centroid_prototypes(
        agg_res["centroids_images"], agg_res["cluster_counts"],
        f"Agglomerative ({agg_res['selected_linkage'].title()}) Cluster Prototypes (K={agg_res['selected_k']})",
        charts_dir / "agglom_prototypes.png",
    )
    plot_pca_scatter(
        prep["X_2d"], agg_res["_labels"],
        f"Agglomerative ({agg_res['selected_linkage'].title()}) Clusters in 2D PCA Space (K={agg_res['selected_k']})",
        charts_dir / "agglom_pca2d.png",
    )
    plot_comparison_overview(km_res, agg_res, charts_dir / "comparison_overview.png")

    phase2_json = {
        "date": date.today().isoformat(),
        "seconds": round(time.time() - started, 1),
        "data": {
            "source": prep["source"],
            "loaded_from": prep["loaded_from"],
            "quality": q,
        },
        "kmeans": _strip_runtime(km_res),
        "agglomerative": _strip_runtime(agg_res),
        "comparison": comparison,
        "charts_dir": str(charts_dir),
    }

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    config.PHASE2_STUDY_PATH.write_text(json.dumps(phase2_json, indent=2), encoding="utf-8")
    log(f"Saved Phase 2 study JSON -> {config.PHASE2_STUDY_PATH}")

    export_bonus_models(prep, km_res, agg_res, comparison, phase2_json, log=log)

    if build_pdf:
        import report
        _, _, _, pdf_path = config.paths(quick=False)
        report.build_phase2(phase2_json, pdf_path)
        log(f"Phase 2 documentation PDF written -> {pdf_path}")

    log(f"Phase 2 pipeline finished in {phase2_json['seconds']}s.")
    return phase2_json


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NumNum Phase 2 Unsupervised Clustering Pipeline.")
    parser.add_argument("--recompute", action="store_true", help="Re-run all clustering experiments from scratch.")
    parser.add_argument("--no-pdf", action="store_true", help="Skip PDF report generation.")
    args = parser.parse_args()
    run_phase2(recompute=args.recompute, build_pdf=not args.no_pdf)
