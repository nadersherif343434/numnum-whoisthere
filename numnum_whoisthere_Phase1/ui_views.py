"""HTML builders for the header, dialogs, prediction results, digit map and leaderboard."""
import base64
import io

import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from models import CORE, UNSUPERVISED
from ui_style import DIGIT_COLORS, PALETTES

_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{}</svg>'
ICON_MOON = _SVG.format('<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/>')
ICON_SUN = _SVG.format(
    '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>'
)
ICON_INFO = _SVG.format('<circle cx="12" cy="12" r="9"/><path d="M12 16v-4M12 8h.01"/>')
ICON_X = _SVG.format('<path d="M6 6l12 12M18 6L6 18"/>')


def tile(d, size="sm"):
    return f'<span class="tile {size}" style="--c:{DIGIT_COLORS[d]}">{d}</span>'


def pill(name):
    kind = "uns" if name in UNSUPERVISED else "sup"
    text = "Unsupervised" if kind == "uns" else "Supervised"
    return f'<span class="pill {kind}">{text}</span>'


def message_card(title, text):
    return f'<div class="empty"><div class="empty-title">{title}</div><div class="empty-text">{text}</div></div>'


def png_uri(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def data_uri(arr, px, resample):
    pixels = (255 - np.clip(arr, 0, 1) * 255).astype(np.uint8)
    return png_uri(Image.fromarray(pixels).resize((px, px), resample))


def header_html(n):
    swatches = "".join(
        f'<button class="sw" data-palette="{name}" style="--s:{color}" title="{name.title()} palette" '
        f'aria-label="{name.title()} palette" aria-pressed="{"true" if name == "bubblegum" else "false"}">{index}</button>'
        for index, (name, color) in enumerate(PALETTES)
    )
    return (
        '<header class="top"><div class="brand"><h1>NumNum ... Who is there?</h1>'
        f"<p>Draw a digit and see how {n} algorithms read it.</p></div>"
        '<div class="controls">'
        f'<div class="swatches" role="group" aria-label="Color palette">{swatches}</div>'
        '<button class="ctl" data-action="mode" aria-label="Switch between light and dark theme">'
        f'<span class="when-light">{ICON_MOON}Dark</span><span class="when-dark">{ICON_SUN}Light</span></button>'
        f'<button class="ctl" data-action="about" aria-haspopup="dialog">{ICON_INFO}About</button>'
        "</div></header>"
    )


def about_html(n, n_train, n_extra, n_test):
    n_uns = len(UNSUPERVISED)
    marks = "".join(tile(d) for d in range(10))
    return (
        '<div class="modal" id="about-modal" role="dialog" aria-modal="true" aria-labelledby="about-title">'
        '<div class="modal-card">'
        f'<button class="modal-x" data-action="close" aria-label="Close about dialog">{ICON_X}</button>'
        f'<div class="marks">{marks}</div>'
        '<h2 id="about-title">About NumNum ... Who is there?</h2>'
        f"<p>NumNum ... Who is there? compares how {n} machine learning algorithms read the same handwritten digit. "
        "Everything runs on your own computer.</p>"
        "<h3>How a drawing becomes an answer</h3>"
        "<ol>"
        "<li>Your drawing is cropped, scaled to fit 20 by 20 pixels and centered in a 28 by 28 frame, "
        "the way MNIST digits are prepared.</li>"
        "<li>Each selected model gives a probability for every digit from 0 to 9.</li>"
        "<li>The hard vote is the answer most models chose. The soft vote is the digit with the "
        "highest average probability.</li>"
        "</ol>"
        "<h3>Supervised and unsupervised models</h3>"
        f"<p>{n - n_uns} models learn from digits that come with labels. {n_uns} models never see a label "
        "while learning: they group the training images by pixel similarity, then each group is named "
        "after the digit most common inside it.</p>"
        "<h3>Data and tips</h3>"
        f"<p>The five main models (Logistic Regression, KNN, Naive Bayes, Decision Tree, Random Forest) were "
        f"tuned and trained on {n_train:,} MNIST images; the others were trained on {n_extra:,}. All are scored "
        f"on {n_test:,} test images (see the Leaderboard tab). They read best when the digit is large, centered "
        "and drawn in one clean stroke.</p>"
        '<p class="fine">Built with Python, scikit-learn and Gradio.</p>'
        "</div></div>"
    )


def algorithm_modal_html():
    return (
        '<div class="modal" id="algorithm-modal" role="dialog" aria-modal="true" aria-labelledby="algorithm-title">'
        '<div class="modal-card">'
        f'<button class="modal-x" data-action="close-algorithm" aria-label="Close algorithm explanation">{ICON_X}</button>'
        '<h2 id="algorithm-title">Algorithm</h2>'
        '<h3>Simple steps</h3><ol id="algorithm-steps"></ol>'
        '<h3>Example</h3><p id="algorithm-example"></p>'
        '<h3>More information</h3><p id="algorithm-info"></p>'
        '<h3>Why it helps</h3><p id="algorithm-strength"></p>'
        '<h3>When it can struggle</h3><p id="algorithm-limits"></p>'
        "</div></div>"
    )


STAGE_HEAD = (
    '<div class="stage-head"><h2>Draw a digit</h2>'
    "<p>Make it large and centered, in one clean stroke. Results update as you draw.</p></div>"
)

LIVE_IDLE = (
    '<div class="live idle"><span class="tile lg ghost">?</span><div><div class="live-title">Waiting for your drawing</div>'
    '<div class="live-sub">The answer shows up here as you draw.</div></div></div>'
)


def live_card(hard, soft, mean_probs):
    note = "" if hard == soft else f" The hard vote says {hard}."
    return (
        f'<div class="live">{tile(soft, "lg")}<div><div class="live-title">Most likely {soft}</div>'
        f'<div class="live-sub">{mean_probs[soft]:.0%} average confidence.{note}</div></div></div>'
    )


def result_card(hard, soft, counts, mean_probs, n_models):
    chips = "".join(
        f'<span class="chip" style="--c:{DIGIT_COLORS[d]}"><b>{d}</b> {c} vote{"s" if c != 1 else ""}</span>'
        for d, c in sorted(counts.items(), key=lambda t: -t[1])
    )
    bars = "".join(
        f'<div class="bar-row{" top" if d == soft else ""}"><span class="bar-label">{d}</span>'
        f'<span class="bar-track"><i style="width:{max(p * 100, 0.6):.1f}%;background:{DIGIT_COLORS[d]}"></i></span>'
        f'<span class="bar-val">{p:.0%}</span></div>'
        for d, p in enumerate(mean_probs)
    )
    tip = (
        '<div class="tip">Low confidence. Try drawing the digit larger, in one clean stroke.</div>'
        if mean_probs.max() < 0.5
        else ""
    )
    return (
        '<div class="result"><div class="verdicts">'
        f'<div class="verdict"><div class="label">Hard vote</div>{tile(hard, "xl")}'
        f'<div class="sub">Most common answer among {n_models} model{"s" if n_models != 1 else ""}</div></div>'
        f'<div class="verdict"><div class="label">Soft vote</div>{tile(soft, "xl")}'
        f'<div class="sub">Highest average probability, {mean_probs[soft]:.0%}</div></div>'
        f'<div class="verdict grow"><div class="label">Who voted for what</div><div class="chips">{chips}</div></div>'
        f'</div>{tip}<div class="label">Average probability per digit</div><div class="bars">{bars}</div></div>'
    )


def votes_card(rows, hard):
    html = ""
    for r in rows:
        d, c = r["pred"], r["conf"]
        cls = "vrow" if d == hard else "vrow dissent"
        html += (
            f'<div class="{cls}"><div class="vname">{r["name"]}{pill(r["name"])}</div>{tile(d)}'
            f'<span class="bar-track"><i style="width:{c * 100:.0f}%;background:{DIGIT_COLORS[d]}"></i></span>'
            f'<span class="bar-val">{c:.0%}</span></div>'
        )
    return f'<div class="sub wide">Highlighted rows disagree with the hard vote.</div><div class="votes">{html}</div>'


def hood_card(x, selected, models):
    shots = [(data_uri(x, 112, Image.NEAREST), "What the models see", "28 by 28 pixels")]
    for name in selected:
        if name in UNSUPERVISED:
            proto, cid, digit = models[name].prototype(x.reshape(1, -1))
            shots.append((data_uri(proto, 112, Image.BICUBIC), name, f"Cluster {cid}, named {digit}"))
    inner = "".join(
        f'<figure class="shot"><img src="{u}" alt="{t}"><figcaption><b>{t}</b><span>{s}</span></figcaption></figure>'
        for u, t, s in shots
    )
    return (
        '<div class="label">Your drawing next to the average image of the cluster each unsupervised model matched</div>'
        f'<div class="shots">{inner}</div>'
    )


def make_map(bundle, x_flat=None):
    """Transparent PNG with mid-tone text, so one image works on both light and dark themes."""
    muted = "#8E86A8"
    fig = Figure(figsize=(6.6, 4.6), dpi=120)
    ax = fig.subplots()
    ax.set_facecolor("none")
    for d in range(10):
        m = bundle["map_y"] == d
        ax.scatter(bundle["map_xy"][m, 0], bundle["map_xy"][m, 1], s=11, c=DIGIT_COLORS[d], alpha=0.65, linewidths=0, label=str(d))
    if x_flat is not None:
        px, py = bundle["pca2"].transform(x_flat)[0]
        ax.scatter([px], [py], s=420, marker="*", c="#FACC15", edgecolors="#2B2540", linewidths=1.6, zorder=5, label="You")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, labelsize=8, colors=muted)
    ax.grid(color=muted, alpha=0.22, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Where your digit lands on a 2D PCA map of 2,500 training digits",
                 loc="left", fontsize=10, color=muted, fontweight="bold")
    ax.legend(ncol=6, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.06),
              markerscale=1.6, labelcolor=muted)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True)
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return f'<img class="map" src="{uri}" alt="2D map of training digits with your drawing marked by a star">'


def leaderboard_html(board, n_train, n_extra, n_test):
    rows = ""
    for name, kind, accuracy in sorted(board, key=lambda r: -r[2]):
        cls = {"Supervised": "sup", "Unsupervised": "uns", "Ensemble": "ens"}[kind]
        width = max(accuracy - 0.5, 0) / 0.5 * 100
        trained = ("" if kind == "Ensemble" else
                   f'<span class="trained">{"Tuned, " if name in CORE else ""}trained on '
                   f'{n_train if name in CORE else n_extra:,}</span>')
        rows += (
            '<div class="lrow"><div class="vname">'
            f'<div class="model-name"><b>{name}</b><button class="algo-info" data-algorithm="{name}" aria-label="Explain {name}">i</button></div>'
            f'<span class="pill {cls}">{kind}</span>{trained}</div>'
            f'<span class="bar-track"><i class="{cls}" style="width:{width:.1f}%"></i></span>'
            f'<span class="bar-val strong">{accuracy:.2%}</span></div>'
        )
    return (
        f'<div class="sub wide">Accuracy on the {n_test:,} MNIST test images. Bars start at 50%.</div>'
        f'<div class="votes">{rows}</div>'
        '<div class="note"><b>How unsupervised models vote.</b> K-Means, Gaussian Mixture and Agglomerative (Ward) '
        "sort the training images into clusters using pixels only. Each cluster is then named after the digit "
        "most common inside it, and that name is the model's vote. Digit labels are never used to form the clusters.</div>"
    )
