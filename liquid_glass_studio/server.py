"""NumNum ... Who is there? — Liquid Glass Studio FastAPI Backend.

Loads the pre-exported Phase 1 & Phase 2 .joblib bundles from ../numnum_whoisthere_Phase2
with ZERO retraining and serves:
  - /                       -> Liquid Glass Editorial Frontend
  - /static/*               -> ES modules, styles, assets
  - /charts/p1/*            -> Phase 1 artifact PNG charts (8 graphs)
  - /charts/p2/*            -> Phase 2 artifact PNG charts (10 graphs)
  - GET  /api/health        -> Startup & bundle health status
  - GET  /api/summary       -> Real study metrics, leaderboards, metadata & chart catalog
  - GET  /api/graphs        -> Curated metadata catalog for all 18 Phase 1 & Phase 2 graphs
  - GET  /api/sample/{d}    -> Real 28x28 MNIST sample digit (pixels + PNG data URL)
  - GET  /api/sliders/config      -> PCA slider bounds & sample preset vectors (16 components)
  - POST /api/sliders/reconstruct -> Reconstruct 28x28 digit from 16 PCA slider values
  - GET  /api/sample-csv    -> Downloadable 5-digit sample MNIST CSV (784 pixel columns)
  - POST /api/predict       -> Single-record classification, 10-model voting & clustering
  - POST /api/predict-csv   -> Batch CSV upload classification, voting, clustering & 5-nearest
"""
from __future__ import annotations

import base64
import io
import json
import sys
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from scipy import ndimage

STUDIO_DIR = Path(__file__).resolve().parent
STATIC_DIR = STUDIO_DIR / "static"
PHASE2_DIR = STUDIO_DIR.parent / "numnum_whoisthere_Phase2"

if str(PHASE2_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR))

import config  # noqa: E402
import data  # noqa: E402
from algorithms import agglomerative as agglom_algo  # noqa: E402
from algorithms import kmeans as kmeans_algo  # noqa: E402
from models import UNSUPERVISED  # noqa: E402
from report_pdf import build_full_report_pdf  # noqa: E402

P1_CHARTS = PHASE2_DIR / "artifacts" / "charts"
P2_CHARTS = PHASE2_DIR / "artifacts" / "charts_phase2"

GRAPHS_CATALOG: list[dict[str, str]] = [
    # Phase 1 — Supervised Classification (8 graphs)
    {
        "id": "p1-samples",
        "phase": "Phase 1",
        "category": "Dataset",
        "title": "MNIST Sample Grid",
        "description": "Examples of real handwritten digits from 0 to 9. Every picture is a tiny 28×28 black-and-white grid of numbers.",
        "takeaway": "Takeaway: Handwriting varies in tilt and thickness across all 10 digits.",
        "url": "/charts/p1/samples.png",
        "filename": "samples.png",
    },
    {
        "id": "p1-class-dist",
        "phase": "Phase 1",
        "category": "Dataset",
        "title": "Class Distribution",
        "description": "Counts how many images exist for each digit (0–9). All bars are nearly the same height, so no digit is unfair or missing.",
        "takeaway": "Takeaway: The dataset is balanced — no oversampling needed.",
        "url": "/charts/p1/class_distribution.png",
        "filename": "class_distribution.png",
    },
    {
        "id": "p1-mean-images",
        "phase": "Phase 1",
        "category": "Dataset",
        "title": "Class Mean Prototypes",
        "description": "The average shape of each digit when you blend thousands of writings together. This shows the core strokes models learn.",
        "takeaway": "Takeaway: Bright centers carry the signal; outer edges are mostly blank.",
        "url": "/charts/p1/mean_images.png",
        "filename": "mean_images.png",
    },
    {
        "id": "p1-model-acc",
        "phase": "Phase 1",
        "category": "Evaluation",
        "title": "Model Accuracy Comparison",
        "description": "Shows how often each trained model guessed the right digit on unseen test images. Higher bars mean better accuracy.",
        "takeaway": "Takeaway: KNN wins with 97.60% test accuracy, ahead of Random Forest (96.99%).",
        "url": "/charts/p1/model_accuracy.png",
        "filename": "model_accuracy.png",
    },
    {
        "id": "p1-confusion",
        "phase": "Phase 1",
        "category": "Evaluation",
        "title": "Confusion Matrices",
        "description": "A grid comparing the real digit to the model's guess. Bright boxes on the diagonal mean correct answers; outside ones show mix-ups.",
        "takeaway": "Takeaway: Most mistakes happen between look-alike digits like 4↔9 and 3↔8.",
        "url": "/charts/p1/confusion_matrices.png",
        "filename": "confusion_matrices.png",
    },
    {
        "id": "p1-tuning-knn",
        "phase": "Phase 1",
        "category": "Tuning",
        "title": "KNN Hyperparameter Sweep",
        "description": "Tests how many neighbors (K) KNN should ask before guessing a digit. The peak shows the best number of neighbors.",
        "takeaway": "Takeaway: Small distance-weighted K with PCA(50) scores 97.84% CV accuracy.",
        "url": "/charts/p1/tuning_knn.png",
        "filename": "tuning_knn.png",
    },
    {
        "id": "p1-tuning-rf",
        "phase": "Phase 1",
        "category": "Tuning",
        "title": "Random Forest Depth Tuning",
        "description": "Checks how deep each tree in the 150-tree forest should grow. Deeper trees learn finer strokes until accuracy levels off.",
        "takeaway": "Takeaway: Unlimited/deep trees unlock 96.99% test accuracy cleanly.",
        "url": "/charts/p1/tuning_random_forest.png",
        "filename": "tuning_random_forest.png",
    },
    {
        "id": "p1-tuning-dt",
        "phase": "Phase 1",
        "category": "Tuning",
        "title": "Decision Tree Depth Tuning",
        "description": "Shows how a single tree improves as it asks more yes/no pixel questions, then slows down once it becomes too complex.",
        "takeaway": "Takeaway: Tuning depth balances simplicity and accuracy at 87.94%.",
        "url": "/charts/p1/tuning_decision_tree.png",
        "filename": "tuning_decision_tree.png",
    },
    # Phase 2 — Unsupervised Clustering (10 graphs)
    {
        "id": "p2-km-elbow",
        "phase": "Phase 2",
        "category": "K-Means",
        "title": "K-Means Elbow & Silhouette",
        "description": "Tests K = 2 to 15 groups without any labels. The elbow bend shows where adding more groups stops helping much.",
        "takeaway": "Takeaway: K = 8 hits the sweet spot (Silhouette 0.1054, inertia 132,599).",
        "url": "/charts/p2/kmeans_elbow_silhouette.png",
        "filename": "kmeans_elbow_silhouette.png",
    },
    {
        "id": "p2-km-dist",
        "phase": "Phase 2",
        "category": "K-Means",
        "title": "K-Means Cluster Distribution",
        "description": "Shows how many digits landed inside each of the 8 K-Means groups. Even bars mean no group swallowed the others.",
        "takeaway": "Takeaway: Balanced clusters (397–773 digits each; 1.95x balance ratio).",
        "url": "/charts/p2/kmeans_distribution.png",
        "filename": "kmeans_distribution.png",
    },
    {
        "id": "p2-km-pca2d",
        "phase": "Phase 2",
        "category": "K-Means",
        "title": "K-Means 2D PCA Projection",
        "description": "Squashes 784 pixels down to a flat 2D map so we can see all 5,000 unlabeled digits colored by their K-Means group.",
        "takeaway": "Takeaway: Similar stroke styles naturally sit close together in space.",
        "url": "/charts/p2/kmeans_pca2d.png",
        "filename": "kmeans_pca2d.png",
    },
    {
        "id": "p2-km-proto",
        "phase": "Phase 2",
        "category": "K-Means",
        "title": "K-Means Centroid Prototypes",
        "description": "Draws the average picture inside each unlabeled group. Even without being told any digits, clear number shapes appear!",
        "takeaway": "Takeaway: K-Means rediscovers digit shapes using only pixel similarity.",
        "url": "/charts/p2/kmeans_prototypes.png",
        "filename": "kmeans_prototypes.png",
    },
    {
        "id": "p2-agg-dendro",
        "phase": "Phase 2",
        "category": "Agglomerative",
        "title": "Ward Linkage Dendrogram",
        "description": "A family tree showing how digits merge into bigger groups step by step. The horizontal cut line picks the final number of clusters.",
        "takeaway": "Takeaway: Cutting at distance 61.16 produces 15 well-formed Ward groups.",
        "url": "/charts/p2/agglom_dendrogram.png",
        "filename": "agglom_dendrogram.png",
    },
    {
        "id": "p2-agg-linkage",
        "phase": "Phase 2",
        "category": "Agglomerative",
        "title": "Linkage Method Comparison",
        "description": "Compares 4 ways of measuring group distance: Ward, Complete, Average, and Single. Not every high score means good groups!",
        "takeaway": "Takeaway: Single scored 0.2116 by putting 100% of digits in one huge pile — rejected.",
        "url": "/charts/p2/agglom_linkage_comparison.png",
        "filename": "agglom_linkage_comparison.png",
    },
    {
        "id": "p2-agg-dist",
        "phase": "Phase 2",
        "category": "Agglomerative",
        "title": "Agglomerative Cluster Distribution",
        "description": "Shows how many digits ended up in each of the 15 Ward clusters. Every cluster has a healthy, usable share of records.",
        "takeaway": "Takeaway: Largest group is only 10.3% (2.50x balance ratio).",
        "url": "/charts/p2/agglom_distribution.png",
        "filename": "agglom_distribution.png",
    },
    {
        "id": "p2-agg-pca2d",
        "phase": "Phase 2",
        "category": "Agglomerative",
        "title": "Agglomerative 2D PCA Projection",
        "description": "Plots the 5,000 unlabeled digits in 2D colored by their 15 Ward clusters so you can compare how finely Ward splits space.",
        "takeaway": "Takeaway: Ward breaks broad digit zones into tighter writing sub-styles.",
        "url": "/charts/p2/agglom_pca2d.png",
        "filename": "agglom_pca2d.png",
    },
    {
        "id": "p2-agg-proto",
        "phase": "Phase 2",
        "category": "Agglomerative",
        "title": "Ward Cluster Prototypes",
        "description": "The average 28×28 image for each of the 15 Ward groups. Notice how slanted and thick versions of digits get their own cluster.",
        "takeaway": "Takeaway: Fine-grained style clusters appear without reading any labels.",
        "url": "/charts/p2/agglom_prototypes.png",
        "filename": "agglom_prototypes.png",
    },
    {
        "id": "p2-comparison",
        "phase": "Phase 2",
        "category": "Comparison",
        "title": "K-Means vs Agglomerative Overview",
        "description": "Places our best K-Means model (K=8) side by side with our best Ward model (K=15) on cluster score and group balance.",
        "takeaway": "Takeaway: K-Means (K=8) wins Phase 2 — cleaner score, better balance, direct predict().",
        "url": "/charts/p2/comparison_overview.png",
        "filename": "comparison_overview.png",
    },
]


class StudioState:
    def __init__(self) -> None:
        self.clf_bundle: dict[str, Any] | None = None
        self.clu_bundle: dict[str, Any] | None = None
        self.p1_bundle: dict[str, Any] | None = None
        self.p1_study: dict[str, Any] | None = None
        self.p2_study: dict[str, Any] | None = None
        self.loaded: bool = False
        self.load_error: str | None = None


STATE = StudioState()


def _load_artifacts() -> None:
    try:
        if config.BEST_CLASSIFIER_PATH.exists():
            STATE.clf_bundle = joblib.load(config.BEST_CLASSIFIER_PATH)
        if config.BEST_CLUSTERING_PATH.exists():
            STATE.clu_bundle = joblib.load(config.BEST_CLUSTERING_PATH)

        _, study_file, model_file, _ = config.paths(quick=False)
        if model_file.exists():
            STATE.p1_bundle = joblib.load(model_file)
            models_dict = STATE.p1_bundle.get("models", {})
            if "Random Forest" in models_dict:
                rf_pipe = models_dict["Random Forest"]
                if hasattr(rf_pipe, "named_steps") and "model" in rf_pipe.named_steps:
                    rf_pipe.named_steps["model"].n_jobs = 1

        if study_file.exists():
            STATE.p1_study = json.loads(study_file.read_text(encoding="utf-8"))
        if config.PHASE2_STUDY_PATH.exists():
            STATE.p2_study = json.loads(config.PHASE2_STUDY_PATH.read_text(encoding="utf-8"))

        STATE.loaded = bool(STATE.clf_bundle and STATE.clu_bundle)
    except Exception as exc:
        STATE.load_error = f"{type(exc).__name__}: {exc}"
        STATE.loaded = False


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_artifacts()
    yield


app = FastAPI(title="NumNum Liquid Glass Studio", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static assets & real artifact chart directories
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if P1_CHARTS.exists():
    app.mount("/charts/p1", StaticFiles(directory=str(P1_CHARTS)), name="charts_p1")
if P2_CHARTS.exists():
    app.mount("/charts/p2", StaticFiles(directory=str(P2_CHARTS)), name="charts_p2")


def _array_to_png_data_url(img_01: np.ndarray, size: int = 112, transparent: bool = True) -> str:
    """Renders a 28x28 [0..1] MNIST digit into a crisp PNG data URL."""
    arr = np.clip(np.asarray(img_01, dtype=np.float32).reshape(28, 28), 0.0, 1.0)
    if transparent:
        rgba = np.zeros((28, 28, 4), dtype=np.uint8)
        rgba[..., 0] = 255
        rgba[..., 1] = 255
        rgba[..., 2] = 255
        rgba[..., 3] = np.round(arr * 255.0).astype(np.uint8)
        pil_img = Image.fromarray(rgba, mode="RGBA")
    else:
        gray = np.round((1.0 - arr) * 255.0).astype(np.uint8)
        pil_img = Image.fromarray(gray, mode="L")
    if size != 28:
        pil_img = pil_img.resize((size, size), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _preprocess_canvas_image(data_url: str) -> np.ndarray:
    """Converts drawn canvas / PNG / JPG / WebP / BMP / rasterized SVG into an MNIST-aligned 28x28 [0..1] array.

    Enhanced specifically to prevent thin handwritten 7s from being misclassified as 1s:
      1. Auto-detects transparent alpha strokes vs opaque light/dark backgrounds (auto polarity).
      2. Tight bounding-box crop around non-empty ink pixels with small margin.
      3. Subtle morphological dilation to preserve thin horizontal strokes (top bar of '7') before downsampling.
      4. Strict aspect-ratio-preserving resize so longest side fits 20x20 using smooth BILINEAR filtering.
      5. Center-of-mass (centroid) alignment inside 28x28 + gentle Gaussian anti-aliasing + robust normalization.
    """
    _, b64 = data_url.split(",", 1) if "," in data_url else ("", data_url)
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw)).convert("RGBA")

    bg_check = np.asarray(img)
    alpha = bg_check[..., 3].astype(np.float32) / 255.0
    rgb = bg_check[..., :3].astype(np.float32) / 255.0
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    if alpha.mean() < 0.85:
        # Transparent background: check whether ink RGB is dark (e.g. black SVG on transparent) or light
        ink_mask = alpha > 0.15
        if np.any(ink_mask):
            gray = alpha
        else:
            gray = np.zeros_like(alpha)
    else:
        # Opaque background: detect perimeter luminance and invert dark-on-light images
        border = np.concatenate([lum[0, :], lum[-1, :], lum[:, 0], lum[:, -1]])
        gray = (1.0 - lum) if float(np.median(border)) > 0.5 else lum

    gray = np.clip(gray, 0.0, 1.0)
    mask = gray > 0.06
    if not np.any(mask):
        return np.zeros((1, 784), dtype=np.float32)

    # Tight bounding-box crop around ink
    ys, xs = np.where(mask)
    pad = 2
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(gray.shape[0], int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(gray.shape[1], int(xs.max()) + 1 + pad)
    crop = gray[y0:y1, x0:x1]

    # Preserve thin horizontal strokes (critical for '7' top bar vs '1') using proportional dilation
    h, w = crop.shape
    max_dim = max(h, w, 1)
    if max_dim >= 40:
        dil_size = max(2, min(7, int(round(max_dim / 36.0))))
        crop = ndimage.grey_dilation(crop, size=(dil_size, dil_size))

    # Strict aspect-ratio-preserving resize so longest side fits 20px using smooth BILINEAR resampling
    scale = 20.0 / max_dim
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    crop_pil = Image.fromarray(np.round(np.clip(crop, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    crop_resized = crop_pil.resize((new_w, new_h), Image.Resampling.BILINEAR)
    resized_arr = np.asarray(crop_resized, dtype=np.float32) / 255.0

    # Place inside 28x28 frame and align by Center of Mass (standard MNIST normalization)
    canvas = np.zeros((28, 28), dtype=np.float32)
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized_arr

    if float(canvas.sum()) > 1e-4:
        cy, cx = ndimage.center_of_mass(canvas)
        shift_y = 13.5 - float(cy)
        shift_x = 13.5 - float(cx)
        canvas = ndimage.shift(canvas, shift=(shift_y, shift_x), order=1, mode="constant", cval=0.0)

    # Gentle anti-aliasing + robust 99th-percentile contrast normalization
    canvas = ndimage.gaussian_filter(np.clip(canvas, 0.0, 1.0), sigma=0.35)
    nz = canvas[canvas > 0.05]
    ref = float(np.percentile(nz, 98)) if nz.size > 0 else float(canvas.max())
    if ref > 0.08:
        canvas = np.clip(canvas / ref, 0.0, 1.0)
    return canvas.reshape(1, 784).astype(np.float32)


def _vote_all_models(models_dict: dict[str, Any], x_flat: np.ndarray) -> dict[str, Any]:
    rows = []
    all_probs = []
    for name, model in models_dict.items():
        probs = model.predict_proba(x_flat)[0]
        pred = int(np.argmax(probs))
        rows.append({
            "name": name,
            "pred": pred,
            "conf": round(float(probs[pred]), 4),
            "kind": "unsupervised" if name in UNSUPERVISED else "supervised",
        })
        all_probs.append(probs)

    mean_probs = np.mean(all_probs, axis=0)
    soft_winner = int(np.argmax(mean_probs))
    counts = Counter(r["pred"] for r in rows)
    top = max(counts.values())
    tied = [d for d, c in counts.items() if c == top]
    hard_winner = max(tied, key=lambda d: mean_probs[d])

    return {
        "rows": rows,
        "hard_winner": int(hard_winner),
        "soft_winner": int(soft_winner),
        "agreement_count": int(counts[hard_winner]),
        "total_voters": len(rows),
        "mean_probs": [round(float(p), 4) for p in mean_probs],
        "vote_tally": {str(k): int(v) for k, v in sorted(counts.items())},
    }


def _get_sample_digit_array(digit: int) -> np.ndarray:
    if digit < 0 or digit > 9:
        raise HTTPException(status_code=400, detail="Digit must be between 0 and 9.")
    if STATE.clf_bundle and "sample_digits" in STATE.clf_bundle:
        samples = STATE.clf_bundle["sample_digits"]
        if digit in samples:
            return np.asarray(samples[digit], dtype=np.float32).reshape(784)
        if str(digit) in samples:
            return np.asarray(samples[str(digit)], dtype=np.float32).reshape(784)
    if STATE.clu_bundle and "X_train_original" in STATE.clu_bundle:
        X = STATE.clu_bundle["X_train_original"]
        return (np.asarray(X[digit % len(X)], dtype=np.float32) / 255.0).reshape(784)
    raise HTTPException(status_code=503, detail="Model bundles are not loaded.")


def _extract_centroid_png(sub_bundle: dict[str, Any], cluster_id: int) -> str | None:
    for key in ("centroids_images", "prototype_images"):
        imgs = sub_bundle.get(key)
        if imgs is not None and cluster_id < len(imgs):
            return _array_to_png_data_url(np.asarray(imgs[cluster_id], dtype=np.float32), size=112)
    if STATE.clu_bundle and "X_train_original" in STATE.clu_bundle and "cluster_labels" in sub_bundle:
        labels = np.asarray(sub_bundle["cluster_labels"])
        mask = labels == cluster_id
        if np.any(mask):
            mean_img = (STATE.clu_bundle["X_train_original"][mask].mean(axis=0) / 255.0).clip(0.0, 1.0)
            return _array_to_png_data_url(mean_img, size=112)
    return None


def _run_single_inference(x_01: np.ndarray, algo: str) -> dict[str, Any]:
    """Runs Phase 1 best classifier, 10-model voting, and Phase 2 clustering on one (1, 784) row."""
    best_model = STATE.clf_bundle["model"]
    best_probs = best_model.predict_proba(x_01)[0]
    best_pred = int(np.argmax(best_probs))

    voting = None
    if STATE.p1_bundle and STATE.p1_bundle.get("models"):
        voting = _vote_all_models(STATE.p1_bundle["models"], x_01)

    algo_key = "agglomerative" if algo.lower().startswith("agg") else "kmeans"
    X_scaled = data.transform_unsupervised(
        x_01,
        STATE.clu_bundle["variance_threshold"],
        STATE.clu_bundle["scaler"],
        STATE.clu_bundle["pca"],
    )
    pt_2d = STATE.clu_bundle["pca_2d"].transform(X_scaled)[0]

    if algo_key == "kmeans":
        sub = STATE.clu_bundle["kmeans"]
        res = kmeans_algo.assign_and_find_nearest(
            sub["model"],
            X_scaled,
            STATE.clu_bundle["X_train_scaled"],
            STATE.clu_bundle["X_train_original"],
            sub["cluster_labels"],
            top_n=config.NEAREST_NEIGHBORS_K,
        )[0]
        algo_label = "K-Means Clustering (K=8)"
    else:
        sub = STATE.clu_bundle["agglomerative"]
        res = agglom_algo.assign_and_find_nearest(
            sub["centroids_scaled"],
            X_scaled,
            STATE.clu_bundle["X_train_scaled"],
            STATE.clu_bundle["X_train_original"],
            sub["cluster_labels"],
            top_n=config.NEAREST_NEIGHBORS_K,
        )[0]
        algo_label = "Agglomerative Ward (K=15)"

    labels = np.asarray(sub["cluster_labels"], dtype=int)
    counts = np.bincount(labels).astype(int).tolist()
    cid = int(res["cluster"])

    nearest_payload = [
        {
            "rank": int(item["rank"]),
            "train_index": int(item["train_index"]),
            "distance": round(float(item["distance"]), 3),
            "image_url": _array_to_png_data_url(item["image"], size=84),
        }
        for item in res["nearest_records"]
    ]

    top3_idx = np.argsort(best_probs)[::-1][:3]
    top3 = [{"digit": int(d), "prob": round(float(best_probs[d]), 4)} for d in top3_idx]
    preview_url = _array_to_png_data_url(x_01, size=140)

    return {
        "input_preview": preview_url,
        "model_vision_url": preview_url,
        "classification": {
            "model_name": STATE.clf_bundle["model_name"],
            "prediction": best_pred,
            "confidence": round(float(best_probs[best_pred]), 4),
            "probabilities": [round(float(p), 4) for p in best_probs],
            "top3": top3,
        },
        "voting": voting,
        "clustering": {
            "algo": algo_key,
            "algo_label": algo_label,
            "cluster_id": cid,
            "cluster_size": int(res["cluster_size"]),
            "total_records": int(len(labels)),
            "cluster_share": round(float(res["cluster_size"] / max(len(labels), 1)), 4),
            "cluster_counts": counts,
            "centroid_url": _extract_centroid_png(sub, cid),
            "pca_2d": [round(float(pt_2d[0]), 3), round(float(pt_2d[1]), 3)],
            "nearest_records": nearest_payload,
        },
    }


@app.get("/")
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "loaded": STATE.loaded,
        "load_error": STATE.load_error,
        "has_p1_models": bool(STATE.p1_bundle and STATE.p1_bundle.get("models")),
        "has_p1_study": STATE.p1_study is not None,
        "has_p2_study": STATE.p2_study is not None,
        "graph_count": len([g for g in GRAPHS_CATALOG if (P1_CHARTS / g["filename"]).exists() or (P2_CHARTS / g["filename"]).exists()]),
    }


@app.get("/api/graphs")
def api_graphs() -> JSONResponse:
    available = []
    for g in GRAPHS_CATALOG:
        base_dir = P1_CHARTS if g["phase"] == "Phase 1" else P2_CHARTS
        if (base_dir / g["filename"]).exists():
            available.append(g)
    return JSONResponse({
        "total": len(available),
        "phase1_count": sum(1 for g in available if g["phase"] == "Phase 1"),
        "phase2_count": sum(1 for g in available if g["phase"] == "Phase 2"),
        "graphs": available,
    })


@app.get("/api/summary")
def api_summary() -> JSONResponse:
    p1_models_table = [
        {"id": "knn", "name": "KNN (PCA + Distance)", "phase": "Phase 1", "type": "Supervised", "cv": "97.84%", "test": "97.60%", "detail": "K=3 · PCA(50) · Distance-Weighted", "badge": "Best Classifier", "chart": "/charts/p1/tuning_knn.png"},
        {"id": "rf", "name": "Random Forest", "phase": "Phase 1", "type": "Supervised", "cv": "96.82%", "test": "96.99%", "detail": "150 Trees · Tuned Max Depth", "badge": "Ensemble", "chart": "/charts/p1/tuning_random_forest.png"},
        {"id": "logreg", "name": "Logistic Regression", "phase": "Phase 1", "type": "Supervised", "cv": "91.97%", "test": "92.63%", "detail": "Multinomial · 300 Max Iter", "badge": "Linear", "chart": "/charts/p1/model_accuracy.png"},
        {"id": "dt", "name": "Decision Tree", "phase": "Phase 1", "type": "Supervised", "cv": "87.26%", "test": "87.94%", "detail": "Gini Split · Depth Sweep", "badge": "Interpretable", "chart": "/charts/p1/tuning_decision_tree.png"},
        {"id": "nb", "name": "Gaussian Naive Bayes", "phase": "Phase 1", "type": "Supervised", "cv": "86.98%", "test": "87.75%", "detail": "PCA(50) · Probabilistic", "badge": "Baseline", "chart": "/charts/p1/confusion_matrices.png"},
        {"id": "kmeans", "name": "K-Means Clustering", "phase": "Phase 2", "type": "Unsupervised", "cv": "Sil 0.1054", "test": "K = 8", "detail": "Inertia 132,598.7 · Balance 1.95x", "badge": "Best Clustering", "chart": "/charts/p2/kmeans_elbow_silhouette.png"},
        {"id": "ward", "name": "Agglomerative (Ward)", "phase": "Phase 2", "type": "Unsupervised", "cv": "Sil 0.0776", "test": "K = 15", "detail": "Cutoff 61.16 · Max Share 10.3%", "badge": "Hierarchical", "chart": "/charts/p2/agglom_dendrogram.png"},
        {"id": "single", "name": "Agglomerative (Single)", "phase": "Phase 2", "type": "Unsupervised", "cv": "Sil 0.2116*", "test": "K = 2", "detail": "Outlier Trap · 100.0% Mega-Cluster", "badge": "Rejected", "chart": "/charts/p2/agglom_linkage_comparison.png"},
    ]

    p1_names = list(STATE.p1_bundle["models"].keys()) if (STATE.p1_bundle and "models" in STATE.p1_bundle) else []
    clf_name = STATE.clf_bundle["model_name"] if STATE.clf_bundle else "KNN"
    clf_cv = float(STATE.clf_bundle["cv_accuracy"]) if (STATE.clf_bundle and "cv_accuracy" in STATE.clf_bundle) else 0.9784
    clf_test = float(STATE.clf_bundle["test_accuracy"]) if (STATE.clf_bundle and "test_accuracy" in STATE.clf_bundle) else 0.9760

    km_counts = np.bincount(np.asarray(STATE.clu_bundle["kmeans"]["cluster_labels"])).astype(int).tolist() if STATE.clu_bundle else []
    agg_counts = np.bincount(np.asarray(STATE.clu_bundle["agglomerative"]["cluster_labels"])).astype(int).tolist() if STATE.clu_bundle else []

    return JSONResponse({
        "brand": "NUMNUM",
        "subtitle": "WHO IS THERE?",
        "institution": "Future University in Egypt — FCIT",
        "team": [
            {"name": "Nader Sherif", "id": "20231538", "role": "ML Pipeline & UI"},
            {"name": "Ahmed Badr", "id": "20235622", "role": "Classification & Tuning"},
            {"name": "Hamza Sayed", "id": "20232888", "role": "Clustering & Evaluation"},
        ],
        "faculty": ["Dr. Hanaa Mobarez", "TA. Salma", "TA. Norhan"],
        "loaded": STATE.loaded,
        "load_error": STATE.load_error,
        "best_classifier": {
            "name": clf_name,
            "cv_accuracy": round(clf_cv, 4),
            "test_accuracy": round(clf_test, 4),
            "voter_count": len(p1_names) or 10,
            "voters": p1_names,
        },
        "clustering": {
            "kmeans_k": len(km_counts) or 8,
            "kmeans_counts": km_counts,
            "agglom_k": len(agg_counts) or 15,
            "agglom_counts": agg_counts,
            "variance_retained": 73.10,
            "samples": 5000,
            "dropped_border_pixels": 121,
        },
        "leaderboard": p1_models_table,
        "graphs": GRAPHS_CATALOG,
    })


@app.get("/api/sample/{digit}")
def api_sample(digit: int) -> JSONResponse:
    arr = _get_sample_digit_array(digit)
    return JSONResponse({
        "digit": digit,
        "pixels": [round(float(x), 4) for x in arr.tolist()],
        "image_url": _array_to_png_data_url(arr, size=140),
    })


@app.get("/api/sliders/config")
def api_sliders_config() -> JSONResponse:
    if not STATE.loaded or not STATE.clf_bundle:
        raise HTTPException(status_code=503, detail="Model bundle not loaded.")
    slider_pca = STATE.clf_bundle["slider_pca"]
    bounds = np.asarray(STATE.clf_bundle["slider_bounds"], dtype=float)
    n_comp = int(slider_pca.n_components_)
    presets: dict[str, list[float]] = {"blank": [0.0] * n_comp}
    for d in range(10):
        vec = _get_sample_digit_array(d).reshape(1, 784)
        pcs = slider_pca.transform(vec)[0]
        presets[str(d)] = [round(float(v), 3) for v in pcs]
    return JSONResponse({
        "n_components": n_comp,
        "bounds": [
            {"index": i, "label": f"PC {i + 1}", "min": round(float(bounds[i, 0]), 2), "max": round(float(bounds[i, 1]), 2)}
            for i in range(n_comp)
        ],
        "presets": presets,
    })


class ReconstructRequest(BaseModel):
    components: list[float]


@app.post("/api/sliders/reconstruct")
def api_sliders_reconstruct(req: ReconstructRequest) -> JSONResponse:
    if not STATE.loaded or not STATE.clf_bundle:
        raise HTTPException(status_code=503, detail="Model bundle not loaded.")
    slider_pca = STATE.clf_bundle["slider_pca"]
    n_comp = int(slider_pca.n_components_)
    if len(req.components) != n_comp:
        raise HTTPException(status_code=400, detail=f"Expected {n_comp} components, got {len(req.components)}.")
    arr = np.asarray(req.components, dtype=np.float32).reshape(1, -1)
    recon = np.clip(slider_pca.inverse_transform(arr)[0], 0.0, 1.0).astype(np.float32)
    return JSONResponse({
        "pixels": [round(float(x), 4) for x in recon.tolist()],
        "image_url": _array_to_png_data_url(recon, size=140),
    })


@app.get("/api/sample-csv")
def api_sample_csv() -> Response:
    if not STATE.loaded or not STATE.clf_bundle:
        raise HTTPException(status_code=503, detail="Model bundle not loaded.")
    rows = []
    for d in (0, 2, 3, 7, 8):
        img_255 = np.round(_get_sample_digit_array(d).reshape(-1) * 255.0).astype(int)
        rows.append(img_255)
    df = pd.DataFrame(rows, columns=[f"pixel_{i}" for i in range(784)])
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="sample_mnist_test.csv"'},
    )


class PredictRequest(BaseModel):
    image_data: str | None = None
    pixels: list[float] | None = None
    algo: str = "kmeans"


@app.post("/api/predict")
def api_predict(req: PredictRequest) -> JSONResponse:
    if not STATE.loaded or not STATE.clf_bundle or not STATE.clu_bundle:
        raise HTTPException(status_code=503, detail=f"ML bundles unavailable. {STATE.load_error or 'Missing artifacts.'}")

    if req.pixels is not None:
        if len(req.pixels) != 784:
            raise HTTPException(status_code=400, detail=f"Expected 784 pixels, got {len(req.pixels)}.")
        x_01 = data.normalize_pixel_input(np.asarray(req.pixels, dtype=np.float32).reshape(1, 784))
    elif req.image_data:
        x_01 = _preprocess_canvas_image(req.image_data)
    else:
        raise HTTPException(status_code=400, detail="Provide either image_data or pixels.")

    if float(x_01.max()) < 0.02:
        raise HTTPException(status_code=400, detail="Canvas is empty. Draw a digit or pick a sample (0–9).")

    return JSONResponse(_run_single_inference(x_01, req.algo))


@app.post("/api/predict-csv")
async def api_predict_csv(
    file: UploadFile = File(...),
    algo: str = Form("kmeans"),
) -> JSONResponse:
    if not STATE.loaded or not STATE.clf_bundle or not STATE.clu_bundle:
        raise HTTPException(status_code=503, detail="ML bundles unavailable.")
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV file: {exc}")

    dropped_cols = [c for c in df.columns if c.strip().lower() in ("label", "target", "class", "y", "digit")]
    if dropped_cols:
        df = df.drop(columns=dropped_cols)

    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] != 784:
        raise HTTPException(status_code=400, detail=f"Expected 784 numeric pixel features (28×28), found {num_df.shape[1]}.")
    if len(num_df) == 0:
        raise HTTPException(status_code=400, detail="CSV contains zero data rows.")

    total_rows = int(len(num_df))
    capped = min(total_rows, 50)
    X_01 = data.normalize_pixel_input(num_df.iloc[:capped].to_numpy(dtype=np.float32))

    records = []
    for i in range(len(X_01)):
        inf = _run_single_inference(X_01[i:i + 1], algo)
        inf["record_index"] = i
        records.append(inf)

    return JSONResponse({
        "filename": file.filename or "upload.csv",
        "algo": "agglomerative" if algo.lower().startswith("agg") else "kmeans",
        "total_rows": total_rows,
        "processed_rows": len(records),
        "dropped_columns": dropped_cols,
        "records": records,
    })


@app.get("/api/report/pdf")
def api_report_pdf(
    last_pred: str | None = None,
    last_conf: str | None = None,
    last_cluster: str | None = None,
    last_algo: str | None = None,
) -> Response:
    latest = None
    if last_pred is not None:
        latest = {
            "pred": last_pred,
            "conf": last_conf or "—",
            "cluster": last_cluster or "—",
            "algo": last_algo or "—",
        }
    pdf_bytes = build_full_report_pdf(P1_CHARTS, P2_CHARTS, latest_prediction=latest)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="NumNum_Full_Project_Report.pdf"'},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8090, log_level="info")
