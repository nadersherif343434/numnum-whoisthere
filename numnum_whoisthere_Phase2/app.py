"""
NumNum_Whoisthere: handwritten digit recognition (MNIST), from data exploration to a live app.

Run:
    pip install -r requirements.txt
    python app.py
Then open http://127.0.0.1:7860

The first run downloads MNIST, explores and cleans it, tunes the models with 5-fold
cross-validation, evaluates them, studies class balance and writes documentation.pdf.
That takes a while (tens of minutes); later runs start straight away.

    python app.py --quick      fast trial on a few thousand images
    python app.py --retrain    train everything again

Optional environment variables:
    MNIST_LOCAL_DIR  folder with the 4 MNIST files (offline use)
    N_TRAIN          images used by the extra models (default 20000)
"""
import inspect
import json
from collections import Counter

import gradio as gr
import joblib
import numpy as np
from PIL import Image
from scipy import ndimage

import config
import phase2_clustering
from models import UNSUPERVISED
from study import arguments, load_or_run
from ui_content import ALGORITHM_INFO, NAIVE_BAYES_INFO
from ui_study import (balance_tab, data_tab, evaluation_tab, phase2_agglom_tab,
                      phase2_comparison_tab, phase2_data_tab, phase2_kmeans_tab,
                      phase2_live_cluster_card, tuning_tab)
from ui_style import CSS, JS, THEME
from ui_views import (LIVE_IDLE, STAGE_HEAD, about_html, algorithm_modal_html, header_html,
                      hood_card, leaderboard_html, live_card, make_map, message_card, result_card,
                      votes_card)


CLEAR_JS = """() => { document.querySelector('.stage-canvas button[aria-label="Clear canvas"]')?.click(); }"""


def vote(models, x_flat, names):
    rows, all_probs = [], []
    for name in names:
        probs = models[name].predict_proba(x_flat)[0]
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


def to_gray(img):
    if isinstance(img, dict):
        img = img.get("composite")
    if img is None:
        return None
    arr = np.asarray(img).astype(float)
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            alpha = arr[..., 3:4] / 255.0
            arr = arr[..., :3] * alpha + 255.0 * (1 - alpha)
        arr = arr[..., :3].mean(axis=2)
    return arr


def preprocess_drawing(img):
    """Turns a canvas drawing into a 28 by 28 image prepared like MNIST (values 0-1)."""
    gray = to_gray(img)
    if gray is None:
        return None
    ink = 255 - gray if np.median(gray) > 127 else gray
    mask = ink > 40
    if not mask.any():
        return None

    rows, cols = np.where(mask)
    crop = ink[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]

    h, w = crop.shape
    scale = 20.0 / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    small = Image.fromarray(crop.clip(0, 255).astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)
    small = np.asarray(small, dtype=float)

    frame = np.zeros((28, 28))
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    frame[top : top + new_h, left : left + new_w] = small

    cy, cx = ndimage.center_of_mass(frame)
    frame = ndimage.shift(frame, (13.5 - cy, 13.5 - cx), order=1)
    frame = frame.clip(0, None)
    return frame / frame.max()


def algorithm_info(study):
    """The explanations, with the settings that training actually chose."""
    info = dict(ALGORITHM_INFO)
    info["Naive Bayes"] = NAIVE_BAYES_INFO[study["nb"]["best"]]
    text = json.dumps(info)
    return text.replace("[K]", str(study["tuning"]["KNN"]["best"])).replace("[TREES]", str(config.FOREST_TREES))


def supported(cls, **opts):
    """Keep only the keyword arguments this Gradio version understands."""
    params = inspect.signature(cls.__init__).parameters
    return {k: v for k, v in opts.items() if k in params}


def build_demo(study, bundle, pdf, p2_study=None, p2_bundle=None):
    models = bundle["models"]
    # one drawing at a time: starting parallel workers would only slow the forest down
    models["Random Forest"].named_steps["model"].n_jobs = 1
    n_train, n_extra, n_test = study["data"]["n_train"], study["n_extra"], study["data"]["n_test"]
    base_map = make_map(bundle)

    def predict(img, sup_sel, uns_sel):
        """Returns: live strip, prediction tab, votes tab, under-the-hood tab, digit map, phase2 cluster tab."""
        selected = [n for n in models if n in (sup_sel or []) or n in (uns_sel or [])]
        x = preprocess_drawing(img)
        if x is None:
            wait = message_card("Nothing drawn yet", "Draw a digit from 0 to 9 on the canvas. Results update as you draw.")
            return LIVE_IDLE, wait, wait, wait, base_map, wait
        flat = x.reshape(1, -1).astype(np.float32)
        p2_html = (
            phase2_live_cluster_card(x.astype(np.float32), p2_bundle)
            if p2_bundle is not None
            else message_card("Phase 2 bundle missing", "Run python phase2_clustering.py first.")
        )
        if not selected:
            none = message_card("No models selected", "Choose at least one model under the canvas.")
            return LIVE_IDLE, none, none, none, make_map(bundle, flat), p2_html

        rows, hard, soft, mean_probs, counts = vote(models, flat, selected)
        return (
            live_card(hard, soft, mean_probs),
            result_card(hard, soft, counts, mean_probs, len(selected)),
            votes_card(rows, hard),
            hood_card(x.astype(np.float32), selected, models),
            make_map(bundle, flat),
            p2_html,
        )

    js = JS.replace("__ALGORITHM_INFO__", algorithm_info(study))
    style = {"theme": THEME, "css": CSS}
    style_in_launch = "css" in inspect.signature(gr.Blocks.launch).parameters
    launch = style if style_in_launch else {}

    with gr.Blocks(title="NumNum ... Who is there?", **({} if style_in_launch else style)) as demo:
        gr.HTML(header_html(len(models)))
        gr.HTML(about_html(len(models), n_train, n_extra, n_test))
        gr.HTML(algorithm_modal_html())
        if study["quick"]:
            gr.HTML('<div class="tip">Quick trial run on a small subset: these scores are not real results.</div>')

        with gr.Column(elem_classes=["nn-card", "stage"]):
            gr.HTML(STAGE_HEAD)
            sketch = gr.Sketchpad(
                label="Drawing canvas",
                type="numpy",
                canvas_size=(560, 560),
                brush=gr.Brush(default_size=26, colors=["#000000"], color_mode="fixed"),
                elem_classes="stage-canvas",
                **supported(
                    gr.Sketchpad,
                    show_label=False,
                    height=560,
                    layers=False,
                    show_download_button=False,
                    show_fullscreen_button=False,
                ),
            )
            with gr.Row():
                btn = gr.Button("Predict", variant="primary")
                clear = gr.Button("Clear", variant="secondary")
            live = gr.HTML(LIVE_IDLE)

        with gr.Column(elem_classes="nn-card"):
            with gr.Accordion("Choose models", open=False):
                sup_box = gr.CheckboxGroup(
                    choices=[m for m in models if m not in UNSUPERVISED],
                    value=[m for m in models if m not in UNSUPERVISED],
                    label="Supervised models",
                    info="Trained with the digit labels.",
                )
                uns_box = gr.CheckboxGroup(
                    choices=list(UNSUPERVISED),
                    value=list(UNSUPERVISED),
                    label="Unsupervised models",
                    info="Cluster the images first, then name each cluster.",
                )

        with gr.Column(elem_classes="nn-card"):
            with gr.Tabs():
                with gr.Tab("Prediction"):
                    result = gr.HTML(message_card("Nothing drawn yet", "Draw a digit from 0 to 9 on the canvas. Results update as you draw."))
                with gr.Tab("Model votes"):
                    votes = gr.HTML(message_card("No votes yet", "Each model's answer and confidence appears here."))
                with gr.Tab("Under the hood"):
                    hood = gr.HTML(message_card("Nothing to show yet", "Draw a digit to see what the models see."))
                    map_out = gr.HTML(base_map)
                with gr.Tab("Phase 2 Clustering"):
                    p2_live = gr.HTML(message_card("Nothing drawn yet", "Draw a digit to see its unsupervised cluster and 5 nearest training records."))
                with gr.Tab("Leaderboard"):
                    gr.HTML(leaderboard_html(study["leaderboard"], n_train, n_extra, n_test))

        if p2_study is not None:
            with gr.Column(elem_classes="nn-card"):
                gr.HTML('<div class="stage-head"><h2>Phase 2 — Unsupervised Clustering</h2>'
                        "<p>Features only (target column excluded): K-Means, Agglomerative Clustering &amp; Comparison.</p></div>")
                with gr.Tabs():
                    with gr.Tab("Data Preparation"):
                        gr.HTML(phase2_data_tab(p2_study))
                    with gr.Tab("K-Means"):
                        gr.HTML(phase2_kmeans_tab(p2_study))
                    with gr.Tab("Agglomerative"):
                        gr.HTML(phase2_agglom_tab(p2_study))
                    with gr.Tab("Comparison"):
                        gr.HTML(phase2_comparison_tab(p2_study))
                    with gr.Tab("Phase 2 Report (PDF)"):
                        gr.HTML('<div class="study"><p>Complete Phase 2 unsupervised clustering report '
                                '(preprocessing, K-Means Elbow &amp; Silhouette, Agglomerative Dendrogram &amp; '
                                'Linkage analysis, comparison, and bonus summary).</p></div>')
                        gr.DownloadButton("Download Phase 2 Report (PDF)", value=str(pdf), variant="primary")

        with gr.Column(elem_classes="nn-card"):
            gr.HTML('<div class="stage-head"><h2>Phase 1 — How the classifiers were built</h2>'
                    "<p>From the raw data to the chosen supervised model.</p></div>")
            with gr.Tabs():
                with gr.Tab("Data"):
                    gr.HTML(data_tab(study))
                with gr.Tab("Tuning"):
                    gr.HTML(tuning_tab(study))
                with gr.Tab("Evaluation"):
                    gr.HTML(evaluation_tab(study))
                with gr.Tab("Class balance"):
                    gr.HTML(balance_tab(study))
                with gr.Tab("Documentation"):
                    gr.HTML('<div class="study"><p>The full documentation, written from these results.</p></div>')
                    gr.DownloadButton("Download documentation (PDF)", value=str(pdf), variant="primary")

        inputs = [sketch, sup_box, uns_box]
        outputs = [live, result, votes, hood, map_out, p2_live]
        btn.click(predict, inputs, outputs)
        sketch.change(predict, inputs, outputs, trigger_mode="always_last", show_progress="hidden")
        sup_box.change(predict, inputs, outputs, show_progress="hidden")
        uns_box.change(predict, inputs, outputs, show_progress="hidden")
        # reset in the browser with the canvas's own button: a server round trip stalls the canvas in Gradio 6
        clear.click(None, None, None, js=CLEAR_JS)
        demo.load(None, None, None, js=js)
    return demo, launch


def main():
    args = arguments("NumNum ... Who is there? (handwritten digit recognition & clustering)")
    study, bundle = load_or_run(args.quick, args.retrain)
    p2_study = phase2_clustering.run_phase2(recompute=False, build_pdf=False)
    p2_bundle = joblib.load(config.BEST_CLUSTERING_PATH) if config.BEST_CLUSTERING_PATH.exists() else None
    pdf = config.paths(args.quick)[3]
    demo, launch = build_demo(study, bundle, pdf, p2_study=p2_study, p2_bundle=p2_bundle)
    demo.launch(allowed_paths=[str(pdf)], **launch)


if __name__ == "__main__":
    main()
