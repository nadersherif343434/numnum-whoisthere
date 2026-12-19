"""NumNum ... Who is there? — Interactive Streamlit Studio (Phase 1 Voting + Phase 2 Clustering).

Combines Phase 1's signature NumNum UI/UX (10 color palettes, Light/Dark mode, Nunito rounded cards,
and the 10-model Hard & Soft Voting System) with every Bonus Part 1 requirement:
  - Loads pre-exported .joblib bundles WITHOUT retraining:
      * artifacts/best_classifier.joblib  (Phase 1 Best Classifier: KNN + preprocessing)
      * artifacts/best_clustering.joblib  (Phase 2 Best Clustering: K-Means + Agglomerative +
                                           preprocessing, original & scaled training records,
                                           cluster labels, and centroids)
      * artifacts/models.joblib           (All 10 Phase 1 voters for Hard/Soft Voting)
  - Phase 1 Classification: Upload CSV + Individual Record Using Sliders + Submit ->
    Best Classifier prediction, 10-class probabilities, AND full 10-model Voting breakdown.
  - Phase 2 Clustering (features only, target excluded): Upload CSV + Individual Record Using
    Sliders + Submit -> Assigned cluster (K-Means predict() or Agglomerative nearest centroid),
    cluster distribution, 2D PCA map, and the 5 nearest training records from the assigned cluster.

Run:
    streamlit run streamlit_app.py
"""
import base64
import io
import json
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
import streamlit as st

import config
import data
from algorithms import agglomerative as agglom_algo
from algorithms import kmeans as kmeans_algo
from models import UNSUPERVISED

st.set_page_config(
    page_title="NumNum ... Who is there? (Phase 1 & Phase 2)",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Exact Phase 1 NumNum visual tokens from ui_style.py
DIGIT_COLORS = [
    "#F43F8E", "#FB7A3C", "#E9A100", "#45B36B", "#14B8A6",
    "#0EA5E9", "#6366F1", "#8B5CF6", "#D946EF", "#64748B",
]

PALETTES = {
    "Bubblegum": "#FF5C9E",
    "Tangerine": "#F97316",
    "Sunshine": "#EAB308",
    "Leaf": "#22C55E",
    "Mint": "#14B8A6",
    "Sky": "#0EA5E9",
    "Ocean": "#3B82F6",
    "Indigo": "#6366F1",
    "Grape": "#7C3AED",
    "Slate": "#64748B",
}

# Native zero-dependency HTML5 Drawing Canvas (Streamlit components v2)
_CANVAS_HTML = """
<div class="nn-draw-wrap">
  <canvas id="nn-canvas" width="320" height="320"></canvas>
  <div class="nn-draw-bar">
    <button id="nn-predict" class="nn-btn primary" type="button">Predict &amp; Cluster</button>
    <button id="nn-clear" class="nn-btn secondary" type="button">Clear</button>
  </div>
</div>
"""

_CANVAS_CSS = """
.nn-draw-wrap {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 10px;
  font-family: 'Nunito', ui-rounded, system-ui, sans-serif;
}
#nn-canvas {
  width: 320px;
  height: 320px;
  background: #ffffff;
  border: 2px solid #e2d9ec;
  border-radius: 22px;
  box-shadow: 0 10px 24px rgba(43, 37, 64, 0.10);
  cursor: crosshair;
  touch-action: none;
}
.nn-draw-bar {
  display: flex;
  gap: 10px;
  width: 320px;
}
.nn-btn {
  flex: 1;
  height: 40px;
  border-radius: 999px;
  font-weight: 700;
  font-size: 14px;
  cursor: pointer;
  border: 1px solid #e2d9ec;
  transition: transform 0.1s ease;
}
.nn-btn:active { transform: scale(0.98); }
.nn-btn.primary {
  background: var(--nn-accent, #FF5C9E);
  color: #ffffff;
  border-color: transparent;
}
.nn-btn.secondary {
  background: #ffffff;
  color: #2B2540;
}
"""

_CANVAS_JS = """
export default function(component) {
  const { data, setStateValue, parentElement } = component;
  const wrap = parentElement.querySelector('.nn-draw-wrap');
  const canvas = parentElement.querySelector('#nn-canvas');
  const clearBtn = parentElement.querySelector('#nn-clear');
  const predBtn = parentElement.querySelector('#nn-predict');
  if (!canvas || canvas.dataset.ready === '1') {
    if (wrap && data && data.accent) wrap.style.setProperty('--nn-accent', data.accent);
    return;
  }
  canvas.dataset.ready = '1';
  if (wrap && data && data.accent) wrap.style.setProperty('--nn-accent', data.accent);

  const ctx = canvas.getContext('2d');
  const fillWhite = () => {
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  };
  fillWhite();

  let drawing = false;
  let hasInk = false;
  let lastX = 0, lastY = 0;

  const getPos = (e) => {
    const r = canvas.getBoundingClientRect();
    return [
      (e.clientX - r.left) * (canvas.width / r.width),
      (e.clientY - r.top) * (canvas.height / r.height),
    ];
  };

  const emitImage = () => {
    setStateValue('image_data', hasInk ? canvas.toDataURL('image/png') : '');
  };

  canvas.addEventListener('pointerdown', (e) => {
    drawing = true;
    hasInk = true;
    canvas.setPointerCapture(e.pointerId);
    [lastX, lastY] = getPos(e);
    ctx.fillStyle = '#000000';
    ctx.beginPath();
    ctx.arc(lastX, lastY, 11, 0, Math.PI * 2);
    ctx.fill();
  });

  canvas.addEventListener('pointermove', (e) => {
    if (!drawing) return;
    const [x, y] = getPos(e);
    ctx.strokeStyle = '#000000';
    ctx.lineWidth = 22;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(lastX, lastY);
    ctx.lineTo(x, y);
    ctx.stroke();
    lastX = x;
    lastY = y;
  });

  const endStroke = () => {
    if (!drawing) return;
    drawing = false;
    emitImage();
  };
  canvas.addEventListener('pointerup', endStroke);
  canvas.addEventListener('pointercancel', endStroke);

  predBtn.addEventListener('click', emitImage);
  clearBtn.addEventListener('click', () => {
    fillWhite();
    hasInk = false;
    setStateValue('image_data', '');
  });
}
"""

_DRAW_CANVAS = st.components.v2.component(
    "numnum_draw_canvas",
    html=_CANVAS_HTML,
    css=_CANVAS_CSS,
    js=_CANVAS_JS,
)


def preprocess_drawn_data_uri(data_uri_str):
    """Exact Phase 1 MNIST preprocessing on a drawn canvas PNG (crop -> 20x20 -> center-of-mass 28x28)."""
    if not data_uri_str or "," not in data_uri_str:
        return None
    raw = base64.b64decode(data_uri_str.split(",", 1)[1])
    img = Image.open(io.BytesIO(raw)).convert("L")
    gray = np.asarray(img, dtype=float)
    ink = 255.0 - gray if np.median(gray) > 127 else gray
    mask = ink > 40
    if not mask.any():
        return None
    rows, cols = np.where(mask)
    crop = ink[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    small = Image.fromarray(crop.clip(0, 255).astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)
    frame = np.zeros((28, 28), dtype=float)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    frame[top : top + new_h, left : left + new_w] = np.asarray(small, dtype=float)
    cy, cx = ndimage.center_of_mass(frame)
    frame = ndimage.shift(frame, (13.5 - cy, 13.5 - cx), order=1).clip(0, None)
    return (frame / max(frame.max(), 1e-6)).astype(np.float32)


def inject_numnum_theme(accent_hex, dark_mode):
    """Injects Phase 1's Nunito rounded theme, .nn-card containers, and palette/dark-mode tokens."""
    if dark_mode:
        bg = "#120F1C"
        card = "#1D1A29"
        card2 = "#262234"
        ink = "#F4EFFA"
        muted = "#A8A0C0"
        line = "rgba(255,255,255,0.10)"
        shadow = "rgba(0,0,0,0.40)"
    else:
        bg = "#FFF6FA"
        card = "#FFFFFF"
        card2 = "#FBF7FC"
        ink = "#2B2540"
        muted = "#6F678A"
        line = "rgba(43,37,64,0.10)"
        shadow = "rgba(255,92,158,0.12)"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');
        :root {{
            --accent: {accent_hex};
            --bg: {bg};
            --card: {card};
            --card2: {card2};
            --ink: {ink};
            --muted: {muted};
            --line: {line};
            --shadow: {shadow};
        }}
        html, body, [class*="css"], .stApp {{
            font-family: 'Nunito', ui-rounded, system-ui, sans-serif !important;
            background-color: var(--bg) !important;
            color: var(--ink) !important;
        }}
        section[data-testid="stSidebar"] {{
            background-color: var(--card) !important;
            border-right: 1px solid var(--line);
        }}
        .nn-hero {{
            background: var(--card);
            border: 1px solid var(--line);
            border-left: 6px solid var(--accent);
            border-radius: 24px;
            padding: 1.35rem 1.7rem;
            box-shadow: 0 12px 28px var(--shadow);
            margin-bottom: 1.1rem;
        }}
        .nn-hero h1 {{
            margin: 0;
            font-size: 2rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: var(--ink);
        }}
        .nn-hero p {{
            margin: 0.35rem 0 0;
            color: var(--muted);
            font-size: 0.96rem;
        }}
        .nn-card {{
            background: var(--card);
            border: 1px solid var(--line);
            border-radius: 22px;
            padding: 1.15rem 1.35rem;
            box-shadow: 0 10px 24px var(--shadow);
            margin-bottom: 1rem;
        }}
        .nn-pill-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 12px;
            margin: 0.6rem 0 1rem;
        }}
        .nn-pill {{
            background: var(--card2);
            border: 1px solid var(--line);
            border-radius: 16px;
            padding: 0.85rem 1rem;
            text-align: center;
        }}
        .nn-pill b {{
            font-size: 1.55rem;
            font-weight: 800;
            color: var(--accent);
            display: block;
            line-height: 1.15;
        }}
        .nn-pill span {{
            font-size: 0.82rem;
            color: var(--muted);
            font-weight: 600;
        }}
        .nn-vote-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(175px, 1fr));
            gap: 10px;
            margin-top: 0.6rem;
        }}
        .nn-vote-card {{
            background: var(--card2);
            border: 1px solid var(--line);
            border-radius: 16px;
            padding: 0.75rem 0.9rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }}
        .nn-vote-card.agree {{
            border-color: var(--accent);
            box-shadow: 0 4px 12px var(--shadow);
        }}
        .nn-vote-name {{
            font-size: 0.85rem;
            font-weight: 700;
            color: var(--ink);
            line-height: 1.2;
        }}
        .nn-vote-conf {{
            font-size: 0.76rem;
            color: var(--muted);
        }}
        .nn-digit-badge {{
            width: 38px;
            height: 38px;
            border-radius: 12px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            color: #fff;
            font-size: 1.2rem;
            font-weight: 800;
            flex: none;
            box-shadow: inset 0 -3px 0 rgba(0,0,0,0.16);
        }}
        .stButton > button[kind="primary"] {{
            background-color: var(--accent) !important;
            border-color: var(--accent) !important;
            border-radius: 999px !important;
            font-weight: 700 !important;
            color: #ffffff !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_all_bundles():
    """Loads exported Phase 1 & Phase 2 .joblib bundles once (zero retraining)."""
    if not config.BEST_CLASSIFIER_PATH.exists() or not config.BEST_CLUSTERING_PATH.exists():
        return None, None, None, None
    clf_bundle = joblib.load(config.BEST_CLASSIFIER_PATH)
    clu_bundle = joblib.load(config.BEST_CLUSTERING_PATH)

    _, study_file, model_file, _ = config.paths(quick=False)
    p1_bundle = joblib.load(model_file) if model_file.exists() else None
    p1_study = json.loads(study_file.read_text(encoding="utf-8")) if study_file.exists() else None
    if p1_bundle and "Random Forest" in p1_bundle["models"]:
        p1_bundle["models"]["Random Forest"].named_steps["model"].n_jobs = 1
    return clf_bundle, clu_bundle, p1_bundle, p1_study


def vote_all_models(models_dict, x_flat, selected_names):
    """Exact Phase 1 Hard & Soft Voting engine across all selected models."""
    rows, all_probs = [], []
    for name in selected_names:
        probs = models_dict[name].predict_proba(x_flat)[0]
        pred = int(probs.argmax())
        rows.append({"name": name, "pred": pred, "conf": float(probs[pred])})
        all_probs.append(probs)

    mean_probs = np.mean(all_probs, axis=0)
    soft = int(np.argmax(mean_probs))
    counts = Counter(r["pred"] for r in rows)
    top = max(counts.values())
    tied = [d for d, c in counts.items() if c == top]
    hard = max(tied, key=lambda d: mean_probs[d])
    return rows, hard, soft, mean_probs, counts


def _fig_digit(img_01, title=""):
    fig, ax = plt.subplots(figsize=(2.05, 2.05))
    ax.imshow(np.asarray(img_01).reshape(28, 28), cmap="gray_r", vmin=0, vmax=1)
    if title:
        ax.set_title(title, fontsize=8.5, fontweight="bold")
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    return fig


def _fig_prob_bar(probs, pred_digit, title="Prediction Probabilities Across All 10 Classes"):
    fig, ax = plt.subplots(figsize=(6.6, 2.75))
    colors = [DIGIT_COLORS[i] if i == pred_digit else "#cbd5e1" for i in range(10)]
    bars = ax.bar(range(10), probs * 100.0, color=colors, width=0.68, edgecolor="#475569", linewidth=0.4)
    ax.bar_label(bars, labels=[f"{p * 100:.1f}%" for p in probs], fontsize=7.5, padding=2)
    ax.set_xticks(range(10))
    ax.set_xlabel("Digit Class")
    ax.set_ylabel("Probability (%)")
    ax.set_ylim(0, 116)
    ax.set_title(title, fontsize=10, fontweight="bold")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def _fig_cluster_dist(counts, accent_hex, highlight_cluster=None, title="Cluster Record Distribution"):
    k = len(counts)
    total = sum(counts)
    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    colors = [accent_hex if i == highlight_cluster else "#6366F1" for i in range(k)]
    bars = ax.bar(range(k), counts, color=colors, width=0.68)
    ax.bar_label(bars, labels=[f"{c}\n({c / total * 100:.1f}%)" for c in counts], fontsize=7, padding=2)
    ax.set_xticks(range(k))
    ax.set_xticklabels([f"C{i}" for i in range(k)])
    ax.set_xlabel("Cluster ID")
    ax.set_ylabel("Training Records")
    ax.set_ylim(0, max(counts) * 1.24)
    ax.set_title(title, fontsize=10, fontweight="bold")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def _fig_pca_with_points(X_2d, labels, new_2d=None, new_labels=None, title="2D PCA Cluster Map"):
    k = int(labels.max()) + 1
    palette = DIGIT_COLORS + ["#bcbd22", "#393b79", "#ad494a", "#637939", "#7b4173"]
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    for c in range(k):
        m = labels == c
        ax.scatter(X_2d[m, 0], X_2d[m, 1], s=7, alpha=0.35, color=palette[c % len(palette)], label=f"C{c}")
    if new_2d is not None and len(new_2d) > 0:
        ax.scatter(
            new_2d[:, 0], new_2d[:, 1],
            s=190, marker="*", color="#111111", edgecolors="#FACC15", linewidth=1.3,
            zorder=10, label="New Input(s)",
        )
        for idx, pt in enumerate(new_2d):
            lbl = f"R{idx}" if new_labels is None else f"R{idx}→C{new_labels[idx]}"
            ax.annotate(lbl, (pt[0], pt[1]), xytext=(6, 6), textcoords="offset points",
                        fontsize=8, fontweight="bold", color="#111111")
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.set_xlabel("PCA Component 1")
    ax.set_ylabel("PCA Component 2")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=7.5, markerscale=1.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(color="#ececec", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def _parse_pixel_csv(uploaded_file):
    df = pd.read_csv(uploaded_file)
    dropped_cols = [c for c in df.columns if c.strip().lower() in ("label", "target", "class", "y", "digit")]
    if dropped_cols:
        df = df.drop(columns=dropped_cols)
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] != 784:
        return None, dropped_cols, f"Expected 784 numeric pixel features (28×28), found {num_df.shape[1]}."
    X_01 = data.normalize_pixel_input(num_df.to_numpy(dtype=np.float32))
    return X_01, dropped_cols, None


def _sample_csv_bytes(sample_digits_dict, count=5):
    rows = []
    for d in list(sample_digits_dict.keys())[:count]:
        img_255 = np.round(np.asarray(sample_digits_dict[d]).reshape(-1) * 255.0).astype(int)
        rows.append(img_255)
    df = pd.DataFrame(rows, columns=[f"pixel_{i}" for i in range(784)])
    return df.to_csv(index=False).encode("utf-8")


def _slider_record_builder(prefix, slider_pca, slider_bounds, sample_digits):
    preset_options = ["Blank"] + [f"Sample Digit {d}" for d in range(10)]
    preset = st.selectbox(
        "Initialize sliders from a sample digit (optional)",
        preset_options,
        index=4,
        key=f"{prefix}_preset",
    )
    if preset == "Blank":
        base_img = np.zeros((1, 784), dtype=np.float32)
    else:
        digit_id = int(preset.split()[-1])
        base_img = np.asarray(sample_digits[digit_id], dtype=np.float32).reshape(1, 784)

    base_pcs = slider_pca.transform(base_img)[0]
    st.caption("Drag the numerical feature sliders below (reconstructed live into a 28×28 digit), then click **Submit**.")

    slider_vals = np.zeros(len(base_pcs), dtype=np.float32)
    cols = st.columns(4)
    for i in range(len(base_pcs)):
        lo, hi = slider_bounds[i]
        default_v = float(np.clip(base_pcs[i], lo, hi))
        with cols[i % 4]:
            slider_vals[i] = st.slider(
                f"Feature PC {i + 1}",
                min_value=float(round(lo, 2)),
                max_value=float(round(hi, 2)),
                value=float(round(default_v, 2)),
                step=0.05,
                key=f"{prefix}_pc_{i}_{preset}",
            )

    reconstructed = slider_pca.inverse_transform(slider_vals.reshape(1, -1))[0]
    reconstructed = np.clip(reconstructed, 0.0, 1.0).astype(np.float32)

    with st.expander("Optional: Fine-tune individual pixel sliders (784 raw features)"):
        row_sel = st.slider("Image Row (0–27)", 0, 27, 14, key=f"{prefix}_px_row")
        px_cols = st.columns(7)
        for c_idx in range(0, 28, 4):
            px_i = row_sel * 28 + c_idx
            with px_cols[c_idx // 4]:
                reconstructed[px_i] = st.slider(
                    f"px({row_sel},{c_idx})",
                    0.0, 1.0, float(round(reconstructed[px_i], 2)), 0.05,
                    key=f"{prefix}_px_{row_sel}_{c_idx}_{preset}",
                )
    return reconstructed


def _render_vote_cards_html(rows, hard_winner):
    cards = []
    for r in rows:
        agree_cls = " agree" if r["pred"] == hard_winner else ""
        badge_color = DIGIT_COLORS[r["pred"]]
        cards.append(
            f'<div class="nn-vote-card{agree_cls}">'
            f'<div><div class="nn-vote-name">{r["name"]}</div>'
            f'<div class="nn-vote-conf">{r["conf"]*100:.1f}% confidence</div></div>'
            f'<div class="nn-digit-badge" style="background:{badge_color};">{r["pred"]}</div>'
            f'</div>'
        )
    return f'<div class="nn-vote-grid">{"".join(cards)}</div>'


def _assign_clustering(clu_bundle, X_01, algo_choice):
    X_scaled = data.transform_unsupervised(
        X_01,
        clu_bundle["variance_threshold"],
        clu_bundle["scaler"],
        clu_bundle["pca"],
    )
    X_2d = clu_bundle["pca_2d"].transform(X_scaled)
    if algo_choice == "K-Means Clustering":
        sub = clu_bundle["kmeans"]
        results = kmeans_algo.assign_and_find_nearest(
            sub["model"], X_scaled,
            clu_bundle["X_train_scaled"], clu_bundle["X_train_original"],
            sub["cluster_labels"], top_n=config.NEAREST_NEIGHBORS_K,
        )
    else:
        sub = clu_bundle["agglomerative"]
        results = agglom_algo.assign_and_find_nearest(
            sub["centroids_scaled"], X_scaled,
            clu_bundle["X_train_scaled"], clu_bundle["X_train_original"],
            sub["cluster_labels"], top_n=config.NEAREST_NEIGHBORS_K,
        )
    return results, X_2d, sub


def render_classification(clf_bundle, p1_bundle):
    st.subheader("Phase 1 — Classification & 10-Model Voting System")
    st.caption(
        f"Exported Best Classifier: **{clf_bundle['model_name']}** "
        f"(CV: **{clf_bundle['cv_accuracy']*100:.2f}%**, Test: **{clf_bundle['test_accuracy']*100:.2f}%**) "
        f"from `artifacts/best_classifier.joblib` + all Phase 1 voters."
    )

    all_models = p1_bundle["models"] if p1_bundle else {clf_bundle["model_name"]: clf_bundle["model"]}
    sup_choices = [m for m in all_models if m not in UNSUPERVISED]
    uns_choices = [m for m in all_models if m in UNSUPERVISED]

    with st.expander("Choose Voting Models (Phase 1 Voting System)", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            sup_sel = st.multiselect("Supervised models", sup_choices, default=sup_choices, key="sup_voters")
        with c2:
            uns_sel = st.multiselect("Unsupervised voters", uns_choices, default=uns_choices, key="uns_voters")
    selected_voters = [m for m in all_models if m in sup_sel or m in uns_sel] or [clf_bundle["model_name"]]

    mode = st.radio(
        "Choose how to enter data:",
        ["Option 1: Upload CSV (Multiple Records)", "Option 2: Individual Record Using Sliders"],
        horizontal=True,
        key="clf_mode",
    )

    best_model = clf_bundle["model"]

    if mode.startswith("Option 1"):
        col_dl, col_up = st.columns([1, 2])
        with col_dl:
            st.download_button(
                "Download Sample Test CSV (5 digits)",
                data=_sample_csv_bytes(clf_bundle["sample_digits"], count=5),
                file_name="sample_mnist_classification.csv",
                mime="text/csv",
            )
        with col_up:
            uploaded = st.file_uploader("Upload CSV with 784 pixel columns", type=["csv"], key="clf_csv")

        if uploaded is not None:
            X_01, dropped, err = _parse_pixel_csv(uploaded)
            if err:
                st.error(err)
                return
            if dropped:
                st.info(f"Ignored target column(s): {', '.join(dropped)}")

            probs = best_model.predict_proba(X_01)
            preds = probs.argmax(axis=1)

            rows = []
            for i in range(len(X_01)):
                _, hard_v, soft_v, _, _ = vote_all_models(all_models, X_01[i : i + 1], selected_voters)
                row = {
                    "Record": i,
                    f"Best Model ({clf_bundle['model_name']})": int(preds[i]),
                    "Confidence": f"{probs[i, preds[i]]*100:.2f}%",
                    "Hard Vote (All)": hard_v,
                    "Soft Vote (All)": soft_v,
                }
                for d in range(10):
                    row[f"P({d})"] = round(float(probs[i, d]), 4)
                rows.append(row)
            res_df = pd.DataFrame(rows)
            st.success(f"Classified **{len(X_01)}** record(s) with {clf_bundle['model_name']} and {len(selected_voters)} voting models.")
            st.dataframe(res_df, use_container_width=True, hide_index=True)

            show_n = min(10, len(X_01))
            img_cols = st.columns(min(5, show_n))
            for i in range(show_n):
                with img_cols[i % 5]:
                    st.pyplot(_fig_digit(X_01[i], f"Rec {i} → Pred: {preds[i]} ({probs[i, preds[i]]*100:.0f}%)"))
                    plt.close("all")

            st.download_button(
                "Download Predictions CSV",
                data=res_df.to_csv(index=False).encode("utf-8"),
                file_name="phase1_predictions.csv",
                mime="text/csv",
            )
    else:
        img_vec = _slider_record_builder(
            "clf", clf_bundle["slider_pca"], clf_bundle["slider_bounds"], clf_bundle["sample_digits"]
        )
        col_prev, col_btn = st.columns([1, 2])
        with col_prev:
            st.pyplot(_fig_digit(img_vec, "Live Input Preview (28×28)"))
            plt.close("all")
        with col_btn:
            st.markdown("#### Submit to Classify & Vote")
            st.write(
                f"Runs the exported best model (**{clf_bundle['model_name']}**) AND collects Hard & Soft votes "
                f"across **{len(selected_voters)}** selected NumNum models."
            )
            submitted = st.button("Submit for Classification", type="primary", key="clf_submit")

        if submitted or st.session_state.get("clf_auto_ran"):
            st.session_state["clf_auto_ran"] = True
            flat = img_vec.reshape(1, -1)
            probs = best_model.predict_proba(flat)[0]
            pred = int(probs.argmax())
            conf = float(probs[pred])

            vote_rows, hard_v, soft_v, mean_probs, counts = vote_all_models(all_models, flat, selected_voters)
            agree = counts[hard_v]

            st.markdown(
                f'<div class="nn-pill-grid">'
                f'<div class="nn-pill"><b style="color:{DIGIT_COLORS[pred]};">{pred}</b><span>Best Model ({clf_bundle["model_name"]}) · {conf*100:.1f}%</span></div>'
                f'<div class="nn-pill"><b style="color:{DIGIT_COLORS[hard_v]};">{hard_v}</b><span>Hard Vote ({agree}/{len(selected_voters)} agree)</span></div>'
                f'<div class="nn-pill"><b style="color:{DIGIT_COLORS[soft_v]};">{soft_v}</b><span>Soft Vote ({mean_probs[soft_v]*100:.1f}% avg prob)</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            t_best, t_votes, t_probs = st.tabs([
                f"Best Model Probabilities ({clf_bundle['model_name']})",
                f"All {len(selected_voters)} Model Votes",
                "Soft-Vote Ensemble Probabilities",
            ])
            with t_best:
                st.pyplot(_fig_prob_bar(probs, pred, f"{clf_bundle['model_name']} — Class Probabilities"))
                plt.close("all")
            with t_votes:
                st.markdown(_render_vote_cards_html(vote_rows, hard_v), unsafe_allow_html=True)
            with t_probs:
                st.pyplot(_fig_prob_bar(mean_probs, soft_v, "Ensemble Soft-Vote Mean Probabilities"))
                plt.close("all")


def render_clustering(clf_bundle, clu_bundle, accent_hex):
    st.subheader("Phase 2 — Unsupervised Clustering (Features Only)")
    st.caption(
        f"Loaded exported bundle: **{clu_bundle['algorithm_name']}** "
        f"(K = {clu_bundle['selected_k']}, Silhouette = {clu_bundle['silhouette']:.4f}) from "
        "`artifacts/best_clustering.joblib`. Target/class column is completely excluded."
    )

    algo_choice = st.selectbox(
        "Clustering Algorithm",
        ["K-Means Clustering", "Agglomerative Clustering"],
        index=0 if clu_bundle["best_model_type"] == "kmeans" else 1,
        help="K-Means assigns via model.predict(); Agglomerative assigns to the nearest scaled training centroid.",
    )
    mode = st.radio(
        "Choose how to enter data:",
        ["Option 1: Upload CSV (Multiple Records)", "Option 2: Individual Record Using Sliders"],
        horizontal=True,
        key="clu_mode",
    )

    if mode.startswith("Option 1"):
        col_dl, col_up = st.columns([1, 2])
        with col_dl:
            st.download_button(
                "Download Sample Unlabeled CSV (5 records)",
                data=_sample_csv_bytes(clf_bundle["sample_digits"], count=5),
                file_name="sample_mnist_unlabeled_clustering.csv",
                mime="text/csv",
            )
        with col_up:
            uploaded = st.file_uploader("Upload Unlabeled CSV (784 pixel features)", type=["csv"], key="clu_csv")

        if uploaded is not None:
            X_01, dropped, err = _parse_pixel_csv(uploaded)
            if err:
                st.error(err)
                return
            if dropped:
                st.warning(f"Target column(s) {', '.join(dropped)} excluded automatically before clustering.")

            results, new_2d, sub = _assign_clustering(clu_bundle, X_01, algo_choice)
            assigned_clusters = [r["cluster"] for r in results]

            summary_df = pd.DataFrame([
                {
                    "Record": r["record_index"],
                    "Assigned Cluster": f"Cluster {r['cluster']}",
                    "Cluster Size": r["cluster_size"],
                    "Nearest Training Distance": round(r["nearest_records"][0]["distance"], 4),
                }
                for r in results
            ])
            st.success(f"Assigned **{len(results)}** record(s) using **{algo_choice}**.")
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            v1, v2 = st.columns(2)
            with v1:
                st.pyplot(_fig_cluster_dist(sub["cluster_counts"], accent_hex, title=f"{algo_choice} Cluster Distribution"))
                plt.close("all")
            with v2:
                st.pyplot(_fig_pca_with_points(
                    clu_bundle["X_train_2d"], sub["cluster_labels"],
                    new_2d=new_2d, new_labels=assigned_clusters,
                    title=f"{algo_choice} — 2D PCA with Uploaded Records",
                ))
                plt.close("all")

            st.markdown("#### Five Nearest Training Records per Uploaded Record")
            for r in results[:10]:
                rec_i = r["record_index"]
                c_id = r["cluster"]
                with st.expander(f"Record {rec_i} → Cluster {c_id} (5 Nearest Training Records)", expanded=(rec_i == 0)):
                    cols = st.columns(6)
                    with cols[0]:
                        st.pyplot(_fig_digit(X_01[rec_i], f"Input Rec {rec_i}"))
                        plt.close("all")
                    for idx, nr in enumerate(r["nearest_records"]):
                        with cols[idx + 1]:
                            st.pyplot(_fig_digit(nr["image"], f"#{nr['rank']} idx={nr['train_index']}\nd={nr['distance']:.2f}"))
                            plt.close("all")
                    st.dataframe(
                        pd.DataFrame([
                            {
                                "Rank": nr["rank"],
                                "Training Record Index": nr["train_index"],
                                "Assigned Cluster": c_id,
                                "Euclidean Distance (Scaled Space)": round(nr["distance"], 4),
                            }
                            for nr in r["nearest_records"]
                        ]),
                        use_container_width=True,
                        hide_index=True,
                    )
    else:
        img_vec = _slider_record_builder(
            "clu", clu_bundle["slider_pca"], clu_bundle["slider_bounds"], clf_bundle["sample_digits"]
        )
        col_prev, col_btn = st.columns([1, 2])
        with col_prev:
            st.pyplot(_fig_digit(img_vec, "Live Input Preview (28×28)"))
            plt.close("all")
        with col_btn:
            st.markdown("#### Submit to Assign Cluster & Find 5 Nearest Records")
            method_note = (
                "`model.predict()` on the scaled PCA record"
                if algo_choice == "K-Means Clustering"
                else "nearest cluster centroid calculated from scaled training data"
            )
            st.write(f"Applies the saved scaler & PCA, assigns the cluster via {method_note}, and finds the **5 nearest training records** in that cluster.")
            submitted = st.button("Submit for Clustering", type="primary", key="clu_submit")

        if submitted or st.session_state.get("clu_auto_ran"):
            st.session_state["clu_auto_ran"] = True
            results, new_2d, sub = _assign_clustering(clu_bundle, img_vec.reshape(1, -1), algo_choice)
            r = results[0]
            c_id = r["cluster"]

            st.markdown(
                f'<div class="nn-pill-grid">'
                f'<div class="nn-pill"><b>Cluster {c_id}</b><span>Assigned by {algo_choice}</span></div>'
                f'<div class="nn-pill"><b>{r["cluster_size"]:,}</b><span>Training Records in Cluster {c_id}</span></div>'
                f'<div class="nn-pill"><b>{r["nearest_records"][0]["distance"]:.3f}</b><span>Closest Training Distance</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            st.markdown(f"#### Cluster {c_id} Prototype & Five Nearest Training Records")
            cols = st.columns(6)
            with cols[0]:
                st.pyplot(_fig_digit(sub["centroids_images"][c_id], f"Cluster {c_id}\nCentroid"))
                plt.close("all")
            for idx, nr in enumerate(r["nearest_records"]):
                with cols[idx + 1]:
                    st.pyplot(_fig_digit(nr["image"], f"#{nr['rank']} idx={nr['train_index']}\nd={nr['distance']:.2f}"))
                    plt.close("all")

            st.dataframe(
                pd.DataFrame([
                    {
                        "Rank": nr["rank"],
                        "Training Record Index": nr["train_index"],
                        "Assigned Cluster": c_id,
                        "Euclidean Distance (Scaled Space)": round(nr["distance"], 4),
                    }
                    for nr in r["nearest_records"]
                ]),
                use_container_width=True,
                hide_index=True,
            )

            v1, v2 = st.columns(2)
            with v1:
                st.pyplot(_fig_cluster_dist(
                    sub["cluster_counts"], accent_hex, highlight_cluster=c_id,
                    title=f"{algo_choice} Cluster Distribution (Assigned: C{c_id})",
                ))
                plt.close("all")
            with v2:
                st.pyplot(_fig_pca_with_points(
                    clu_bundle["X_train_2d"], sub["cluster_labels"],
                    new_2d=new_2d, new_labels=[c_id],
                    title=f"{algo_choice} — 2D PCA Projection",
                ))
                plt.close("all")


def render_study_and_leaderboard(clf_bundle, clu_bundle, p1_study):
    p2 = clu_bundle["phase2_summary"]
    comp = p2["comparison"]
    charts = Path(p2["charts_dir"])

    st.markdown(
        f'<div class="nn-pill-grid">'
        f'<div class="nn-pill"><b>{clf_bundle["model_name"]}</b><span>Phase 1 Best ({clf_bundle["test_accuracy"]*100:.2f}% Test)</span></div>'
        f'<div class="nn-pill"><b>K-Means (K={comp["kmeans_k"]})</b><span>Silhouette {comp["kmeans_silhouette"]:.4f} · {comp["kmeans_balance_ratio"]:.2f}x</span></div>'
        f'<div class="nn-pill"><b>Agglom. ({comp["agglom_linkage"].title()}, K={comp["agglom_k"]})</b><span>Cutoff {comp["agglom_cutoff"]:.2f} · Sil {comp["agglom_silhouette"]:.4f}</span></div>'
        f'<div class="nn-pill"><b>{comp["winner"]}</b><span>Phase 2 Winner</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    t1, t2, t3, t4 = st.tabs([
        "Phase 1 Leaderboard",
        "K-Means Study",
        "Agglomerative & Dendrogram",
        "Comparison & Cluster Explorer",
    ])
    with t1:
        if p1_study and "leaderboard" in p1_study:
            board = sorted(p1_study["leaderboard"], key=lambda r: -r[2])
            st.dataframe(
                pd.DataFrame([
                    {"Voter / Ensemble": n, "Type": kind, "Test Accuracy": f"{acc*100:.2f}%"}
                    for n, kind, acc in board
                ]),
                use_container_width=True,
                hide_index=True,
            )
    with t2:
        if (charts / "kmeans_elbow_silhouette.png").exists():
            st.image(str(charts / "kmeans_elbow_silhouette.png"), use_container_width=True)
        if (charts / "kmeans_prototypes.png").exists():
            st.image(str(charts / "kmeans_prototypes.png"), use_container_width=True)
    with t3:
        if (charts / "agglom_dendrogram.png").exists():
            st.image(str(charts / "agglom_dendrogram.png"), use_container_width=True)
        if (charts / "agglom_linkage_comparison.png").exists():
            st.image(str(charts / "agglom_linkage_comparison.png"), use_container_width=True)
    with t4:
        st.info(comp["justification"])
        if (charts / "comparison_overview.png").exists():
            st.image(str(charts / "comparison_overview.png"), use_container_width=True)
        st.markdown("#### Cluster Explorer")
        exp_algo = st.radio("Inspect:", ["K-Means Clustering", "Agglomerative Clustering"], horizontal=True, key="exp_a")
        sub = clu_bundle["kmeans"] if exp_algo == "K-Means Clustering" else clu_bundle["agglomerative"]
        c_id = st.slider("Cluster ID", 0, sub["selected_k"] - 1, 0, key="exp_c")
        members = np.flatnonzero(sub["cluster_labels"] == c_id)
        cols = st.columns(6)
        with cols[0]:
            st.pyplot(_fig_digit(sub["centroids_images"][c_id], f"C{c_id} Prototype\n(n={len(members)})"))
            plt.close("all")
        for i, idx in enumerate(members[:5]):
            with cols[i + 1]:
                st.pyplot(_fig_digit(clu_bundle["X_train_original"][idx] / 255.0, f"Member #{i+1}\nidx={idx}"))
                plt.close("all")


def render_draw_all_in_one(clf_bundle, clu_bundle, p1_bundle, accent_hex):
    """All-in-One Studio: Draw a digit -> Phase 1 10-Model Voting + Best Classifier + Phase 2 Clustering."""
    st.subheader("Draw & Vote — All-in-One Studio (Phase 1 + Phase 2)")
    st.caption(
        "Draw any digit (0–9) on the canvas to run **all 10 Phase 1 voting models** (Hard & Soft Vote), "
        "the **exported best classifier**, AND **Phase 2 unsupervised clustering** (K-Means + Agglomerative + "
        "5 nearest training records) all at once."
    )

    all_models = p1_bundle["models"] if p1_bundle else {clf_bundle["model_name"]: clf_bundle["model"]}
    sup_choices = [m for m in all_models if m not in UNSUPERVISED]
    uns_choices = [m for m in all_models if m in UNSUPERVISED]

    with st.expander("Choose Models for Voting & Clustering", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            sup_sel = st.multiselect("Supervised Voters", sup_choices, default=sup_choices, key="draw_sup")
        with c2:
            uns_sel = st.multiselect("Unsupervised Voters", uns_choices, default=uns_choices, key="draw_uns")
        with c3:
            p2_algo = st.selectbox(
                "Phase 2 Clustering Model",
                ["K-Means Clustering", "Agglomerative Clustering"],
                index=0 if clu_bundle["best_model_type"] == "kmeans" else 1,
                key="draw_p2_algo",
            )
    selected_voters = [m for m in all_models if m in sup_sel or m in uns_sel] or [clf_bundle["model_name"]]

    col_canvas, col_live = st.columns([1, 1.45])
    with col_canvas:
        canvas_res = _DRAW_CANVAS(
            data={"accent": accent_hex},
            key="numnum_main_canvas",
            on_image_data_change=lambda: None,
        )

    img_data = getattr(canvas_res, "image_data", "") if canvas_res is not None else ""
    x_28 = preprocess_drawn_data_uri(img_data)

    with col_live:
        if x_28 is None:
            st.markdown(
                '<div class="nn-card">'
                '<h3 style="margin-top:0;">Draw a digit from 0 to 9</h3>'
                '<p style="color:var(--muted);margin-bottom:0;">As soon as you finish a stroke (or click '
                '<b>Predict &amp; Cluster</b>), every Phase 1 voter casts its ballot and Phase 2 assigns your '
                'drawing to its unsupervised cluster with the 5 nearest training records.</p>'
                '</div>',
                unsafe_allow_html=True,
            )
            return

        flat = x_28.reshape(1, -1)
        best_probs = clf_bundle["model"].predict_proba(flat)[0]
        best_pred = int(best_probs.argmax())
        vote_rows, hard_v, soft_v, mean_probs, counts = vote_all_models(all_models, flat, selected_voters)
        agree = counts[hard_v]

        p2_res_list, new_2d, sub = _assign_clustering(clu_bundle, flat, p2_algo)
        p2_r = p2_res_list[0]
        c_id = p2_r["cluster"]

        st.markdown(
            f'<div class="nn-pill-grid">'
            f'<div class="nn-pill"><b style="color:{DIGIT_COLORS[hard_v]};">{hard_v}</b><span>Hard Vote ({agree}/{len(selected_voters)} agree)</span></div>'
            f'<div class="nn-pill"><b style="color:{DIGIT_COLORS[soft_v]};">{soft_v}</b><span>Soft Vote ({mean_probs[soft_v]*100:.1f}% prob)</span></div>'
            f'<div class="nn-pill"><b style="color:{DIGIT_COLORS[best_pred]};">{best_pred}</b><span>Best Model ({clf_bundle["model_name"]})</span></div>'
            f'<div class="nn-pill"><b>Cluster {c_id}</b><span>{p2_algo} (n={p2_r["cluster_size"]:,})</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        prev_c1, prev_c2 = st.columns([1, 2.2])
        with prev_c1:
            st.pyplot(_fig_digit(x_28, "What the models see\n(28×28 MNIST)"))
            plt.close("all")
        with prev_c2:
            st.pyplot(_fig_prob_bar(mean_probs, soft_v, "Ensemble Soft-Vote Probabilities (All Voters)"))
            plt.close("all")

    t_votes, t_p2, t_best = st.tabs([
        f"Phase 1 — All {len(selected_voters)} Model Votes",
        f"Phase 2 — {p2_algo} & 5 Nearest Training Records",
        f"Phase 1 — Best Model ({clf_bundle['model_name']}) Probabilities",
    ])
    with t_votes:
        st.markdown(_render_vote_cards_html(vote_rows, hard_v), unsafe_allow_html=True)
    with t_p2:
        st.markdown(f"#### Assigned to **Cluster {c_id}** — Centroid Prototype & 5 Nearest Training Records")
        cols = st.columns(6)
        with cols[0]:
            st.pyplot(_fig_digit(sub["centroids_images"][c_id], f"Cluster {c_id}\nCentroid"))
            plt.close("all")
        for idx, nr in enumerate(p2_r["nearest_records"]):
            with cols[idx + 1]:
                st.pyplot(_fig_digit(nr["image"], f"#{nr['rank']} idx={nr['train_index']}\nd={nr['distance']:.2f}"))
                plt.close("all")
        v1, v2 = st.columns(2)
        with v1:
            st.pyplot(_fig_cluster_dist(
                sub["cluster_counts"], accent_hex, highlight_cluster=c_id,
                title=f"{p2_algo} Cluster Distribution (Assigned: C{c_id})",
            ))
            plt.close("all")
        with v2:
            st.pyplot(_fig_pca_with_points(
                clu_bundle["X_train_2d"], sub["cluster_labels"],
                new_2d=new_2d, new_labels=[c_id],
                title=f"{p2_algo} — 2D PCA Projection",
            ))
            plt.close("all")
    with t_best:
        st.pyplot(_fig_prob_bar(best_probs, best_pred, f"Exported Best Model ({clf_bundle['model_name']}) Probabilities"))
        plt.close("all")


def main():
    with st.sidebar:
        st.markdown("### NumNum Studio")
        palette_name = st.selectbox("Color Palette", list(PALETTES.keys()), index=0)
        dark_mode = st.toggle("Dark Mode", value=False)
        accent_hex = PALETTES[palette_name]

    inject_numnum_theme(accent_hex, dark_mode)

    clf_bundle, clu_bundle, p1_bundle, p1_study = load_all_bundles()
    if clf_bundle is None or clu_bundle is None:
        st.error(
            "Exported `.joblib` model files were not found in `artifacts/`.\n\n"
            "Run `python phase2_clustering.py` first to generate `artifacts/best_classifier.joblib` "
            "and `artifacts/best_clustering.joblib`."
        )
        return

    with st.sidebar:
        st.divider()
        page = st.radio(
            "Section",
            [
                "Draw & Vote (All-in-One)",
                "Classification — Phase 1 (CSV & Sliders)",
                "Clustering — Phase 2 (CSV & Sliders)",
                "Study, Leaderboard & Explorer",
            ],
        )
        st.divider()
        st.markdown("**Exported Models Loaded**")
        st.caption(f"Phase 1: `{config.BEST_CLASSIFIER_PATH.name}` ({clf_bundle['model_name']})")
        st.caption(f"Phase 2: `{config.BEST_CLUSTERING_PATH.name}` ({clu_bundle['algorithm_name']})")
        st.divider()
        st.markdown("**Team Members**")
        for member in config.TEAM_MEMBERS:
            st.caption(f"• {member}")

    st.markdown(
        """
        <div class="nn-hero">
            <h1>NumNum ... Who is there?</h1>
            <p>Future University in Egypt · Machine Learning Fall 2026 · Draw, 10-Model Voting (Phase 1) &amp; Unsupervised Clustering (Phase 2)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if page == "Draw & Vote (All-in-One)":
        render_draw_all_in_one(clf_bundle, clu_bundle, p1_bundle, accent_hex)
    elif page == "Classification — Phase 1 (CSV & Sliders)":
        render_classification(clf_bundle, p1_bundle)
    elif page == "Clustering — Phase 2 (CSV & Sliders)":
        render_clustering(clf_bundle, clu_bundle, accent_hex)
    else:
        render_study_and_leaderboard(clf_bundle, clu_bundle, p1_study)


if __name__ == "__main__":
    main()
