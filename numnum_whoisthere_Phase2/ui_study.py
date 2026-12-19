"""The "How the models were built" section: data, tuning, evaluation and class balance."""
import numpy as np
from PIL import Image

import config
import insights as say
from models import CORE
from ui_views import data_uri


def _table(rows, bold_row=None, first_wide=True):
    """First row is the header; bold_row highlights one body row (0-based)."""
    head = "".join(f"<th>{c}</th>" for c in rows[0])
    body = ""
    for i, row in enumerate(rows[1:]):
        cls = ' class="pick"' if i == bold_row else ""
        body += f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
    cls = "wide-first" if first_wide else ""
    return f'<div class="tscroll"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _title(text):
    return f"<h3>{text}</h3>"


def _note(text):
    return f'<div class="note">{text}</div>'


def _p(text):
    return f"<p>{text}</p>"


def data_tab(study):
    d, e = study["data"], study["data"]["exploration"]
    tr, te = e["train"], e["test"]
    stats = [
        (f"{d['n_train']:,}", "training images"),
        (f"{d['n_test']:,}", "test images"),
        (e["n_features"], "pixel features"),
        (tr["missing_values"] + te["missing_values"], "missing values"),
        (tr["duplicate_images"] + te["duplicate_images"], "duplicate images"),
        (e["constant_pixels"], "constant pixels"),
    ]
    tiles = "".join(f'<div class="stat"><b>{v}</b><span>{t}</span></div>' for v, t in stats)
    counts = d["class_train"]
    bars = "".join(
        f'<div class="bar-row count"><span class="bar-label">{i}</span>'
        f'<span class="bar-track"><i style="width:{c / max(counts) * 100:.1f}%"></i></span>'
        f'<span class="bar-val">{c:,}</span></div>'
        for i, c in enumerate(counts)
    )
    shots = "".join(
        f'<figure class="shot small"><img src="{data_uri(np.array(img).reshape(28, 28), 84, Image.BICUBIC)}" '
        f'alt="average {i}"><figcaption><span>Average {i}</span></figcaption></figure>'
        for i, img in enumerate(d["mean_images"])
    )
    return (
        '<div class="study">'
        + _p(f"Source: {d['source']}. 28 by 28 grayscale images, 10 classes (digits 0 to 9).")
        + f'<div class="stats">{tiles}</div>'
        + _title("Data quality")
        + _table([["Check", "Result"]] + [list(r) for r in say.quality_findings(study)])
        + _note(say.cleaning_summary(study))
        + _title("Class distribution (training)")
        + f'<div class="bars">{bars}</div>'
        + _title("Average image per digit")
        + f'<div class="shots">{shots}</div>'
        + _title("Preprocessing decisions")
        + _table([["Step", "Why"]] + [list(r) for r in say.PREPROCESSING])
        + "</div>"
    )


def _line_chart(t):
    """Inline SVG, coloured by the page theme. Hover a point to read its value."""
    w, h, left, right, top, bottom = 680, 270, 52, 14, 14, 40
    values = t["mean"] + (t["train"] or [])
    low, high = min(values), max(values)
    pad = max((high - low) * 0.12, 0.004)
    low, high = low - pad, min(high + pad, 1.005)
    n = len(t["values"])
    x = lambda i: left + (w - left - right) * (i + 0.5) / n
    y = lambda v: top + (h - top - bottom) * (high - v) / (high - low)

    svg = f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="{t["parameter"]} against accuracy">'
    for v in np.linspace(low, min(high, 1.0), 5):
        svg += (f'<line class="grid" x1="{left}" x2="{w - right}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                f'<text x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{v * 100:.1f}%</text>')
    for i, value in enumerate(t["values"]):
        svg += f'<text x="{x(i):.1f}" y="{h - 22}" text-anchor="middle">{say.label(value)}</text>'
    svg += f'<text x="{(left + w - right) / 2}" y="{h - 4}" text-anchor="middle">{t["parameter"]}</text>'
    series = [("val", "Validation", t["mean"])]
    if t["train"]:
        series.insert(0, ("train", "Training", t["train"]))
    for cls, text, data in series:
        points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(data))
        svg += f'<polyline class="{cls}" points="{points}"/>'
        for i, v in enumerate(data):
            svg += (f'<circle class="{cls}" cx="{x(i):.1f}" cy="{y(v):.1f}" r="4.5">'
                    f'<title>{t["parameter"]} = {say.label(t["values"][i])}: {text.lower()} {say.pct(v)}</title></circle>')
    i = t["best_index"]
    svg += f'<circle class="best" cx="{x(i):.1f}" cy="{y(t["mean"][i]):.1f}" r="10"/></svg>'
    legend = '<div class="legend"><span><i class="val"></i>Mean validation accuracy</span>'
    if t["train"]:
        legend += '<span><i class="train"></i>Mean training accuracy</span>'
    return legend + '<span><i class="best"></i>Selected</span></div>' + svg


def tuning_tab(study):
    html = '<div class="study">' + _p(
        f"Each value was scored with {config.N_FOLDS}-fold cross-validation on the training images only. "
        "The highest mean accuracy wins.")
    for name, t in study["tuning"].items():
        header = [t["parameter"], "Mean accuracy", "Std across folds"]
        rows = [[say.label(v), say.pct(t["mean"][i]), say.points(t["std"][i])]
                for i, v in enumerate(t["values"])]
        if t["train"]:
            header.append("Training accuracy")
            rows = [r + [say.pct(t["train"][i])] for i, r in enumerate(rows)]
        html += (_title(f"{name}: {t['parameter']}") + _line_chart(t)
                 + _table([header] + rows, t["best_index"], first_wide=False)
                 + _note(f"<b>Selected: {say.label(t['best'])}.</b> {say.tuning_reason(study, name)}"))
    scores = study["nb"]["scores"]
    html += (_title("Naive Bayes variant")
             + _table([["Variant", "Mean accuracy", "Std across folds"]] +
                      [[v, say.pct(s["mean"]), say.points(s["std"])] for v, s in scores.items()],
                      list(scores).index(study["nb"]["best"]))
             + _note(say.nb_reason(study)))
    return html + "</div>"


def _confusion(name, matrix):
    head = "".join(f"<th>{j}</th>" for j in range(10))
    body = ""
    for i, row in enumerate(matrix):
        total = max(sum(row), 1)
        cells = ""
        for j, n in enumerate(row):
            share = n / total
            strong = " strong" if share > 0.55 else ""
            cells += (f'<td class="cell{strong}" style="--p:{share * 100:.0f}%" '
                      f'title="True {i} read as {j}: {n} images">{n}</td>')
        body += f"<tr><th>{i}</th>{cells}</tr>"
    return (f'<figure class="cm"><figcaption>{name}</figcaption><div class="tscroll"><table>'
            f'<thead><tr><th></th>{head}</tr></thead><tbody>{body}</tbody></table></div></figure>')


def evaluation_tab(study):
    best = study["best_model"]
    cv, test = study["cv"], study["test"]
    bold = list(CORE).index(best)
    header = ["Model", "Accuracy", "Log loss", "Precision", "Recall", "F1"]
    cv_rows = [[n, say.pct(cv[n]["accuracy"]["mean"]), f"{cv[n]['log_loss']['mean']:.3f}",
                say.pct(cv[n]["precision"]["mean"]), say.pct(cv[n]["recall"]["mean"]),
                say.pct(cv[n]["f1"]["mean"])] for n in CORE]
    test_rows = [[n, say.pct(test[n]["accuracy"]), f"{test[n]['log_loss']:.3f}",
                  say.pct(test[n]["precision"]), say.pct(test[n]["recall"]), say.pct(test[n]["f1"])]
                 for n in CORE]
    pc = test[best]["per_class"]
    mistakes = "; ".join(f"true {a} read as {b} ({n} images)" for a, b, n in say.confusions(study, best))
    return (
        '<div class="study">'
        + _note(f"<b>Best model: {best}.</b> {say.best_reason(study)}")
        + _title("5-fold cross-validation (training set)")
        + _table([header] + cv_rows, bold)
        + _title("Test set")
        + _table([header] + test_rows, bold)
        + _p("Precision, recall and F1 are averaged over the ten digits. Lower log loss is better.")
        + _title("Confusion matrices (test set): rows are the true digit, columns the prediction")
        + '<div class="cms">' + "".join(_confusion(n, test[n]["confusion"]) for n in CORE) + "</div>"
        + _title(f"{best} digit by digit")
        + _table([["Digit", "Precision", "Recall", "F1", "Test images"]] +
                 [[i, say.pct(pc["precision"][i]), say.pct(pc["recall"][i]), say.pct(pc["f1"][i]),
                   f"{pc['support'][i]:,}"] for i in range(10)], first_wide=False)
        + _p(f"Most frequent mistakes: {mistakes}.")
        + "</div>"
    )


def balance_tab(study):
    b = study["balance"]
    before, after = b["before"], b["after"]
    rows = [["Metric (mean of 5 folds)", "Before", "After SMOTE"]]
    for key, text in (("accuracy", "Accuracy"), ("precision", "Macro precision"),
                      ("recall", "Macro recall"), ("f1", "Macro F1")):
        rows.append([text, say.pct(before[key]["mean"]), say.pct(after[key]["mean"])])
    rows.append(["Log loss", f"{before['log_loss']['mean']:.4f}", f"{after['log_loss']['mean']:.4f}"])
    digits = ["Digit"] + list(range(10))
    return (
        '<div class="study">'
        + _note(say.balance_decision(study))
        + _title("Balancing techniques")
        + _table([["Technique", "How it works"]] + [list(r) for r in say.BALANCING_TECHNIQUES])
        + _title("SMOTE is applied inside each training fold only (fold 1 shown)")
        + _table([digits, ["Training, before"] + b["fold1_train_before"],
                  ["Training, after"] + b["fold1_train_after"],
                  ["Validation (unchanged)"] + b["fold1_validation"]])
        + _title(f"{b['model']} before and after")
        + _table(rows)
        + _table([digits, ["Recall before (%)"] + [f"{v * 100:.1f}" for v in before["per_class_recall"]],
                  ["Recall after (%)"] + [f"{v * 100:.1f}" for v in after["per_class_recall"]]])
        + _note(say.balance_effect(study))
        + "</div>"
    )


# ---------------------------------------------------------------------------
# Phase 2: Unsupervised Clustering Tabs (Gradio Studio)
# ---------------------------------------------------------------------------

def _file_data_uri(path):
    """Encodes a saved PNG chart as an inline base64 data URI for Gradio HTML."""
    import base64
    from pathlib import Path

    p = Path(path)
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _chart_img(path, alt):
    uri = _file_data_uri(path)
    if not uri:
        return ""
    return f'<div style="margin:12px 0;text-align:center;"><img src="{uri}" alt="{alt}" style="max-width:100%;border-radius:10px;border:1px solid rgba(128,128,128,0.2);"/></div>'


def phase2_data_tab(p2):
    q = p2["data"]["quality"]
    stats = [
        (f"{q['clustering_rows']:,}", "unlabeled records"),
        (q["n_features_raw"], "raw pixel features"),
        (q["constant_pixels"], "constant pixels dropped"),
        (q["active_features"], "active features"),
        (q["pca_components"], "PCA components"),
        (f"{q['pca_variance_retained'] * 100:.1f}%", "variance retained"),
    ]
    tiles = "".join(f'<div class="stat"><b>{v}</b><span>{t}</span></div>' for v, t in stats)
    return (
        '<div class="study">'
        + _note("<b>Strict target exclusion:</b> The digit class column (y) was completely removed "
                "before any cleaning, scaling, PCA, or clustering.")
        + f'<div class="stats">{tiles}</div>'
        + _title("Unsupervised data quality checks")
        + _table([["Check", "Result"]] + [list(r) for r in say.phase2_quality_rows(p2)])
        + _title("Preprocessing pipeline")
        + _table([["Step", "Why"]] + [list(r) for r in say.phase2_preprocessing_rows(p2)])
        + "</div>"
    )


def phase2_kmeans_tab(p2):
    from pathlib import Path

    km = p2["kmeans"]
    charts = Path(p2["charts_dir"])
    rows = [["K", "Inertia (SSE)", "Silhouette", "Min cluster", "Max cluster", "Balance ratio"]]
    bold = None
    for idx, e in enumerate(km["experiments"]):
        if e["k"] == km["selected_k"]:
            bold = idx
        rows.append([
            str(e["k"]), f"{e['inertia']:,.1f}", f"{e['silhouette']:.4f}",
            f"{e['min_cluster']:,}", f"{e['max_cluster']:,}", f"{e['balance_ratio']:.2f}x",
        ])
    return (
        '<div class="study">'
        + _note(f"<b>Selected K = {km['selected_k']}</b> (Silhouette = {km['silhouette']:.4f}, "
                f"Inertia = {km['inertia']:,.1f}). {km['selection_reason']}")
        + _chart_img(charts / "kmeans_elbow_silhouette.png", "K-Means Elbow and Silhouette")
        + _title("K-Means experiments (K = 2..15)")
        + _table(rows, bold_row=bold, first_wide=False)
        + _title("Cluster distribution & unsupervised prototypes")
        + _chart_img(charts / "kmeans_distribution.png", "K-Means distribution")
        + _chart_img(charts / "kmeans_prototypes.png", "K-Means prototypes")
        + _chart_img(charts / "kmeans_pca2d.png", "K-Means 2D PCA")
        + "</div>"
    )


def phase2_agglom_tab(p2):
    from pathlib import Path

    ag = p2["agglomerative"]
    charts = Path(p2["charts_dir"])
    link_rows = [["Linkage", f"Cutoff (K={ag['selected_k']})", "Silhouette",
                  "Largest cluster %", "Effective clusters", "Balanced?"]]
    bold = None
    for idx, item in enumerate(ag["linkage_summary"]):
        r = item["at_selected_k"]
        if item["linkage"] == ag["selected_linkage"]:
            bold = idx
        link_rows.append([
            item["linkage"].title(), f"{r['cutoff']:.2f}", f"{r['silhouette']:.4f}",
            f"{r['largest_share'] * 100:.1f}%", f"{r['effective_clusters']} / {r['k']}",
            "Yes" if r["balanced"] else "No",
        ])
    return (
        '<div class="study">'
        + _note(f"<b>Selected: {ag['selected_linkage'].title()} linkage, cutoff = {ag['selected_cutoff']:.2f}, "
                f"K = {ag['selected_k']}</b> (Silhouette = {ag['silhouette']:.4f}). {ag['selection_reason']}")
        + _chart_img(charts / "agglom_dendrogram.png", "Agglomerative Dendrogram")
        + _chart_img(charts / "agglom_linkage_comparison.png", "Linkage Comparison")
        + _title(f"Linkage method comparison (at K = {ag['selected_k']})")
        + _table(link_rows, bold_row=bold, first_wide=False)
        + _title("Cluster distribution & unsupervised prototypes")
        + _chart_img(charts / "agglom_distribution.png", "Agglomerative distribution")
        + _chart_img(charts / "agglom_prototypes.png", "Agglomerative prototypes")
        + _chart_img(charts / "agglom_pca2d.png", "Agglomerative 2D PCA")
        + "</div>"
    )


def phase2_comparison_tab(p2):
    from pathlib import Path

    c = p2["comparison"]
    charts = Path(p2["charts_dir"])
    comp_rows = [
        ["Criterion", "K-Means Clustering", "Agglomerative Clustering"],
        ["Selected K", str(c["kmeans_k"]), str(c["agglom_k"])],
        ["Linkage & cutoff", "N/A (centroid-based)",
         f"{c['agglom_linkage'].title()} (cutoff = {c['agglom_cutoff']:.2f})"],
        ["Silhouette Score", f"{c['kmeans_silhouette']:.4f}", f"{c['agglom_silhouette']:.4f}"],
        ["Min / Max cluster size",
         f"{c['kmeans_min_max'][0]:,} / {c['kmeans_min_max'][1]:,}",
         f"{c['agglom_min_max'][0]:,} / {c['agglom_min_max'][1]:,}"],
        ["Balance ratio (max/min)", f"{c['kmeans_balance_ratio']:.2f}x", f"{c['agglom_balance_ratio']:.2f}x"],
    ]
    return (
        '<div class="study">'
        + _note(f"<b>Winner: {c['winner']}.</b> {c['justification']}")
        + _chart_img(charts / "comparison_overview.png", "K-Means vs Agglomerative comparison")
        + _title("Side-by-side comparison")
        + _table(comp_rows)
        + _title("Observations")
        + _table([["Aspect", "Observation"]] + [list(r) for r in say.phase2_comparison_observations(p2)])
        + "</div>"
    )


def phase2_live_cluster_card(x_01, p2_bundle):
    """Assigns a drawn 28x28 image to Phase 2 K-Means & Agglomerative clusters + 5 nearest training records."""
    import data as data_mod
    from algorithms import agglomerative as ag_algo
    from algorithms import kmeans as km_algo

    X_scaled = data_mod.transform_unsupervised(
        x_01.reshape(1, -1),
        p2_bundle["variance_threshold"],
        p2_bundle["scaler"],
        p2_bundle["pca"],
    )
    km_res = km_algo.assign_and_find_nearest(
        p2_bundle["kmeans"]["model"],
        X_scaled,
        p2_bundle["X_train_scaled"],
        p2_bundle["X_train_original"],
        p2_bundle["kmeans"]["cluster_labels"],
        top_n=5,
    )[0]
    ag_res = ag_algo.assign_and_find_nearest(
        p2_bundle["agglomerative"]["centroids_scaled"],
        X_scaled,
        p2_bundle["X_train_scaled"],
        p2_bundle["X_train_original"],
        p2_bundle["agglomerative"]["cluster_labels"],
        top_n=5,
    )[0]

    best_is_km = p2_bundle["best_model_type"] == "kmeans"
    primary = km_res if best_is_km else ag_res
    primary_name = p2_bundle["algorithm_name"]
    proto_img = np.asarray(p2_bundle["centroids_images"][primary["cluster"]]).reshape(28, 28)

    shots = (
        f'<figure class="shot small"><img src="{data_uri(proto_img, 84, Image.BICUBIC)}" '
        f'alt="centroid"><figcaption><span>Cluster {primary["cluster"]} Centroid</span></figcaption></figure>'
    )
    for nr in primary["nearest_records"]:
        shots += (
            f'<figure class="shot small"><img src="{data_uri(nr["image"], 84, Image.BICUBIC)}" '
            f'alt="neighbor {nr["rank"]}"><figcaption><span>#{nr["rank"]} (d={nr["distance"]:.2f})</span></figcaption></figure>'
        )

    return (
        '<div class="study">'
        + _note(
            f"<b>Phase 2 Unsupervised Assignment (No Labels Used):</b> "
            f"K-Means &rarr; <b>Cluster {km_res['cluster']}</b> (size {km_res['cluster_size']:,}) | "
            f"Agglomerative (Ward) &rarr; <b>Cluster {ag_res['cluster']}</b> (size {ag_res['cluster_size']:,})."
        )
        + _title(f"Best model ({primary_name}): Cluster {primary['cluster']} centroid & 5 nearest training records")
        + f'<div class="shots">{shots}</div>'
        + "</div>"
    )
