"""Builds the documentation PDF from the results of study.py."""
import numpy as np
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

import config
import insights as say
from models import CORE

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#6b6b6b"
WIDTH = A4[0] - 3.6 * cm

_base = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=_base["BodyText"], fontSize=10, leading=14, spaceAfter=6)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.5, leading=11, spaceAfter=0)
CELL_BOLD = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold")
H1 = ParagraphStyle("h1", parent=_base["Heading1"], fontSize=15, spaceBefore=12, spaceAfter=8)
H2 = ParagraphStyle("h2", parent=_base["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=5)
TITLE = ParagraphStyle("title", parent=_base["Title"], fontSize=20, leading=25)
CENTER = ParagraphStyle("center", parent=BODY, alignment=1)
CAPTION = ParagraphStyle("caption", parent=BODY, fontSize=8.5, textColor=colors.HexColor(GREY))

MODEL_TEXT = {
    "Logistic Regression":
        "Learns one weight per pixel and digit. The weighted sums are turned into ten "
        "probabilities with the softmax function, and the weights are fitted by minimising log "
        "loss with an L2 penalty. Fast and gives smooth probabilities, but its boundaries are "
        "linear.",
    "KNN":
        "Stores the training images. For a new image it finds the K closest ones (Euclidean "
        "distance) and lets them vote, closer neighbours counting more (distance weighting). "
        "Almost no training time, but prediction is slow and the whole training set must be kept.",
    "Naive Bayes":
        "Applies Bayes' rule assuming that the features are independent once the digit is known. "
        "Very fast. Neighbouring pixels are strongly correlated, so the assumption is not really "
        "true for images.",
    "Decision Tree":
        "Asks a sequence of yes/no questions such as 'is pixel 350 above 0.5?', choosing each "
        "question to reduce Gini impurity the most. Easy to follow, but a single tree overfits "
        "and changes a lot with the data.",
    "Random Forest":
        "Trains many trees, each on a bootstrap sample of the images, and at every split lets the "
        "tree choose only among a random subset of the pixels. The class probabilities of all "
        "trees are averaged, which cancels much of the instability of a single tree.",
}


def _p(text, style=BODY):
    return Paragraph(text.replace("&", "&amp;").replace("<", "&lt;"), style)


def _table(rows, widths=None, bold_row=None):
    """First row is the header; bold_row highlights one body row (0-based)."""
    data = [[_p(str(c), CELL_BOLD if r == 0 or r - 1 == bold_row else CELL) for c in row]
            for r, row in enumerate(rows)]
    table = Table(data, colWidths=widths or [WIDTH / len(rows[0])] * len(rows[0]), repeatRows=1,
                  hAlign="LEFT")
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9c9c9")),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#ececec")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    if bold_row is not None:
        style.append(("BACKGROUND", (0, bold_row + 1), (-1, bold_row + 1), colors.HexColor("#e3effc")))
    table.setStyle(TableStyle(style))
    return table


def _save(fig, folder, name, width=WIDTH):
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    from PIL import Image as Picture

    with Picture.open(path) as im:
        ratio = im.height / im.width
    return Image(str(path), width=width, height=width * ratio)


def _clean_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e4e4e4", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8)


def _class_chart(study, folder):
    counts = study["data"]["class_train"]
    fig = Figure(figsize=(7, 2.8))
    ax = fig.subplots()
    bars = ax.bar(range(10), counts, color=BLUE, width=0.7)
    ax.bar_label(bars, labels=[f"{c:,}" for c in counts], fontsize=7, padding=2)
    ax.set_xticks(range(10))
    ax.set_xlabel("Digit", fontsize=8)
    ax.set_ylabel("Training images", fontsize=8)
    _clean_axes(ax)
    return _save(fig, folder, "class_distribution")


def _digit_grid(images, rows, cols, folder, name, width):
    fig = Figure(figsize=(cols * 0.7, rows * 0.7))
    axes = np.atleast_2d(fig.subplots(rows, cols))
    for ax, image in zip(axes.ravel(), images):
        ax.imshow(np.array(image).reshape(28, 28), cmap="gray_r", vmin=0, vmax=1)
        ax.axis("off")
    return _save(fig, folder, name, width)


def _tuning_chart(study, name, folder):
    t = study["tuning"][name]
    x = range(len(t["values"]))
    fig = Figure(figsize=(7, 3))
    ax = fig.subplots()
    ax.errorbar(x, t["mean"], yerr=t["std"], color=BLUE, marker="o", linewidth=2, capsize=3,
                label="Mean validation accuracy (5 folds)")
    if t["train"]:
        ax.plot(x, t["train"], color=ORANGE, marker="s", linewidth=2, linestyle="--",
                label="Mean training accuracy")
    i = t["best_index"]
    ax.scatter([i], [t["mean"][i]], s=220, facecolors="none", edgecolors="black", linewidths=1.5,
               zorder=5, label=f"Selected: {say.label(t['best'])}")
    ax.set_xticks(list(x), [say.label(v) for v in t["values"]])
    ax.set_xlabel(t["parameter"], fontsize=8)
    ax.set_ylabel("Accuracy", fontsize=8)
    _clean_axes(ax)
    ax.legend(fontsize=7.5, frameon=False, loc="lower center" if t["train"] else "lower left")
    ax.set_title(f"{name}: {t['parameter']} against mean accuracy", fontsize=9, loc="left")
    return _save(fig, folder, "tuning_" + name.lower().replace(" ", "_"))


def _accuracy_chart(study, folder, width):
    names = sorted(CORE, key=lambda n: study["test"][n]["accuracy"])
    fig = Figure(figsize=(7, 3))
    ax = fig.subplots()
    y = np.arange(len(names))
    cv = [study["cv"][n]["accuracy"]["mean"] for n in names]
    test = [study["test"][n]["accuracy"] for n in names]
    for offset, values, color, text in ((0.19, cv, BLUE, "5-fold mean"), (-0.19, test, ORANGE, "Test")):
        bars = ax.barh(y + offset, values, height=0.34, color=color, label=text)
        ax.bar_label(bars, labels=[say.pct(v, 1) for v in values], fontsize=7, padding=2)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1.1)
    ax.tick_params(labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1))
    ax.set_xlabel("Accuracy", fontsize=8)
    return _save(fig, folder, "model_accuracy", width)


def _confusion_figure(study, folder):
    fig = Figure(figsize=(6.6, 9.6), layout="constrained")
    axes = fig.subplots(3, 2).ravel()
    for ax, name in zip(axes, CORE):
        m = np.array(study["test"][name]["confusion"])
        share = m / m.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(10):
            for j in range(10):
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=5.6,
                        color="white" if share[i, j] > 0.55 else "black")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.tick_params(labelsize=7, length=0)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Predicted digit", fontsize=8)
        ax.set_ylabel("True digit", fontsize=8)
    axes[-1].axis("off")
    return _save(fig, folder, "confusion_matrices", width=WIDTH * 0.97)


def _page_number(canvas, doc):
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor(GREY))
    canvas.drawCentredString(A4[0] / 2, 1 * cm, str(doc.page))
    if doc.quick:
        canvas.setFillColor(colors.red)
        canvas.drawString(1.8 * cm, A4[1] - 1 * cm,
                          "QUICK TRIAL RUN ON A SMALL SUBSET - NOT REAL RESULTS")


def build(study, pdf_path):
    folder = config.paths(study["quick"])[0] / "charts"
    folder.mkdir(parents=True, exist_ok=True)
    d, e = study["data"], study["data"]["exploration"]
    best = study["best_model"]
    cv, test = study["cv"], study["test"]
    tuning, balance = study["tuning"], study["balance"]
    total = e["train"]["rows"] + e["test"]["rows"]
    s = []

    # title ----------------------------------------------------------------
    s += [Paragraph("Handwritten Digit Classification", TITLE),
          _p("NumNum ... Who is there? - Machine Learning, Fall 2026, Project Phase 1", CENTER),
          _p("Team members: " + (", ".join(config.TEAM_MEMBERS) or "_" * 45), CENTER),
          _p(f"Results generated on {study['date']} with scikit-learn {study['sklearn']}", CENTER),
          Spacer(1, 8),
          _p(f"Five classifiers are compared on MNIST. {best} performs best, with "
             f"{say.pct(cv[best]['accuracy']['mean'])} mean 5-fold accuracy and "
             f"{say.pct(test[best]['accuracy'])} accuracy on the unseen test set.")]

    # 1 --------------------------------------------------------------------
    s += [Paragraph("1. Dataset description and source", H1),
          _p(f"Source: {d['source']}. In this run the data was {d['loaded_from']}."),
          _p(f"MNIST holds {total:,} grayscale images of handwritten digits, each 28 x 28 pixels. "
             f"Every image is stored as {e['n_features']} numeric features (pixel intensity from "
             f"{e['pixel_min']:.0f} = background to {e['pixel_max']:.0f} = full ink). The target is "
             "the digit, 0 to 9 (10 classes). The standard split is used: "
             f"{e['train']['rows']:,} training and {e['test']['rows']:,} test images."),
          _digit_grid([img for row in d["samples"] for img in row[:8]], 10, 8, folder,
                      "samples", WIDTH * 0.5),
          _p("Eight training examples of every digit.", CAPTION)]

    # 2 --------------------------------------------------------------------
    s += [KeepTogether([
              Paragraph("2. Data exploration, cleaning and preprocessing", H1),
              Paragraph("2.1 Data quality", H2),
              _table([["Check", "Result"]] + [list(r) for r in say.quality_findings(study)],
                     [WIDTH * 0.55, WIDTH * 0.45])]),
          Spacer(1, 6), _p(say.cleaning_summary(study)),
          _p(f"After cleaning: {d['n_train']:,} training and {d['n_test']:,} test images.")]
    share = lambda counts: [f"{c / sum(counts) * 100:.1f}%" for c in counts]
    s += [KeepTogether([
        Paragraph("2.2 Target class distribution", H2),
        _table([["Digit", "Training", "Share", "Test", "Share"]] +
               [[i, f"{d['class_train'][i]:,}", share(d["class_train"])[i],
                 f"{d['class_test'][i]:,}", share(d["class_test"])[i]] for i in range(10)]),
        Spacer(1, 6)]),
        _class_chart(study, folder),
        _p(f"The largest class is {balance['ratio']:.2f} times the smallest, so the classes are "
           "close to balanced. Stratified folds keep these proportions in every fold, and accuracy "
           "is a meaningful selection measure. See section 6."),
        KeepTogether([
            Paragraph("2.3 Preprocessing decisions", H2),
            _table([["Step", "Justification"]] + [list(r) for r in say.PREPROCESSING],
                   [WIDTH * 0.3, WIDTH * 0.7])]),
        Spacer(1, 6),
        _p(f"The {d['pca_components']} principal components used by KNN keep "
           f"{say.pct(d['pca_variance'], 1)} of the pixel variance (measured on the training set "
           "for this description; inside the models PCA is refitted per fold)."),
        _digit_grid(d["mean_images"], 2, 5, folder, "mean_images", WIDTH * 0.5),
        _p("Average training image of each digit.", CAPTION)]

    # 3 --------------------------------------------------------------------
    settings = {
        "Logistic Regression": f"lbfgs solver, L2 penalty (C = 1), at most {config.LOGREG_MAX_ITER} "
                               f"iterations (used {study['logreg_iterations']})",
        "KNN": f"PCA to {d['pca_components']} components, K = {tuning['KNN']['best']}, distance weights",
        "Naive Bayes": study["nb"]["best"],
        "Decision Tree": f"Gini impurity, max_depth = {say.label(tuning['Decision Tree']['best'])}",
        "Random Forest": f"{config.FOREST_TREES} trees, max_depth = "
                         f"{say.label(tuning['Random Forest']['best'])}",
    }
    for i, name in enumerate(CORE, 1):
        heading = [Paragraph("3. Classification models", H1)] if i == 1 else []
        s += [KeepTogether(heading + [Paragraph(f"3.{i} {name}", H2), _p(MODEL_TEXT[name]),
                            _p(f"Configuration used: {settings[name]}.")])]
    variants = list(study["nb"]["scores"])
    s += [KeepTogether([
        Paragraph("3.6 Choosing the Naive Bayes variant", H2),
        _table([["Variant", "Mean accuracy", "Std"]] +
               [[v, say.pct(study["nb"]["scores"][v]["mean"]), say.points(study["nb"]["scores"][v]["std"])]
                for v in variants], bold_row=variants.index(study["nb"]["best"])),
        Spacer(1, 6), _p(say.nb_reason(study))])]

    # 4 --------------------------------------------------------------------
    intro = [Paragraph("4. Hyperparameter experiments", H1),
             _p(f"Every value was scored with stratified {config.N_FOLDS}-fold cross-validation on the "
             f"training set only (shuffled, random seed {config.SEED}, same folds for every value). "
             "The value with the highest mean accuracy is selected.")]
    for i, name in enumerate(("KNN", "Decision Tree", "Random Forest"), 1):
        t = tuning[name]
        header = [t["parameter"], "Mean accuracy", "Std across folds"]
        rows = [[say.label(v), say.pct(t["mean"][j]), say.points(t["std"][j])]
                for j, v in enumerate(t["values"])]
        if t["train"]:
            header.append("Mean training accuracy")
            rows = [r + [say.pct(t["train"][j])] for j, r in enumerate(rows)]
        s += [KeepTogether((intro if i == 1 else []) + [Paragraph(f"4.{i} {name}: {t['parameter']}", H2),
                            _table([header] + rows, bold_row=t["best_index"]),
                            Spacer(1, 8), _tuning_chart(study, name, folder),
                            Paragraph(f"<b>Selected: {say.label(t['best'])}.</b>", BODY),
                            _p(say.tuning_reason(study, name))])]

    # 5 --------------------------------------------------------------------
    s += [PageBreak(), Paragraph("5. Model evaluation results and comparison", H1),
          _p("Accuracy is the share of correct predictions. Precision of a digit is the share of "
             "predictions of that digit that are right; recall is the share of that digit's images "
             "that are found; F1 is their harmonic mean. Precision, recall and F1 are macro "
             "averages (every digit counts equally). Log loss is the average negative logarithm of "
             "the probability given to the true digit: lower is better, and confident mistakes cost "
             "a lot. The confusion matrix counts true digits (rows) against predictions (columns).")]
    header = ["Model", "Accuracy", "Log loss", "Precision", "Recall", "F1"]
    bold = list(CORE).index(best)
    s += [Paragraph("5.1 Cross-validation on the training set (mean of 5 folds)", H2),
          _table([header] + [[n, say.pct(cv[n]["accuracy"]["mean"]), f"{cv[n]['log_loss']['mean']:.3f}",
                              say.pct(cv[n]["precision"]["mean"]), say.pct(cv[n]["recall"]["mean"]),
                              say.pct(cv[n]["f1"]["mean"])] for n in CORE],
                 [WIDTH * 0.25] + [WIDTH * 0.15] * 5, bold),
          Paragraph("5.2 Final evaluation on the unseen test set", H2),
          _table([header] + [[n, say.pct(test[n]["accuracy"]), f"{test[n]['log_loss']:.3f}",
                              say.pct(test[n]["precision"]), say.pct(test[n]["recall"]),
                              say.pct(test[n]["f1"])] for n in CORE],
                 [WIDTH * 0.25] + [WIDTH * 0.15] * 5, bold),
          Spacer(1, 8), _accuracy_chart(study, folder, WIDTH * 0.78),
          KeepTogether([
              Paragraph("5.3 Time cost", H2),
              _table([["Model", "Seconds to fit and score one fold", "Seconds to predict the test set"]] +
                     [[n, f"{cv[n]['seconds_per_fold']:.1f}", f"{test[n]['predict_seconds']:.2f}"]
                      for n in CORE], bold_row=bold)]),
          KeepTogether([Paragraph("5.4 Confusion matrices (test set)", H2),
                        _confusion_figure(study, folder)])]
    pc = test[best]["per_class"]
    s += [KeepTogether([
              Paragraph(f"5.5 Per-digit results of the best model, {best}", H2),
              _table([["Digit", "Precision", "Recall", "F1", "Test images"]] +
                     [[i, say.pct(pc["precision"][i]), say.pct(pc["recall"][i]), say.pct(pc["f1"][i]),
                       f"{pc['support'][i]:,}"] for i in range(10)])]),
          Spacer(1, 6),
          _p("Most frequent mistakes: " + "; ".join(
              f"true {a} read as {b} ({n} images)" for a, b, n in say.confusions(study, best)) + "."),
          Paragraph("5.6 Best model", H2), _p(say.best_reason(study))]

    # 6 --------------------------------------------------------------------
    s += [Paragraph("6. Class imbalance investigation", H1),
          _p(say.class_spread(study))]
    s += [Paragraph("6.1 Balancing techniques", H2)]
    s += [Paragraph(f"<b>{name}.</b> {text}", BODY) for name, text in say.BALANCING_TECHNIQUES]
    s += [Paragraph("6.2 Decision and method", H2), _p(say.balance_decision(study)),
          _p(f"SMOTE is a step of an imbalanced-learn pipeline placed just before {best}. It is "
             "applied only while fitting, to the training part of each fold; the validation part is "
             "never resampled, so no synthetic or copied information leaks into the evaluation."),
          KeepTogether([_table([["Digit"] + [str(i) for i in range(10)],
                  ["Fold 1 training, before"] + balance["fold1_train_before"],
                  ["Fold 1 training, after"] + balance["fold1_train_after"],
                  ["Fold 1 validation (unchanged)"] + balance["fold1_validation"]],
                 [WIDTH * 0.2] + [WIDTH * 0.08] * 10)])]
    before, after = balance["before"], balance["after"]
    rows = [["Metric (mean of 5 folds)", "Before", "After SMOTE", "Change"]]
    for key, text in (("accuracy", "Accuracy"), ("precision", "Macro precision"),
                      ("recall", "Macro recall"), ("f1", "Macro F1"), ("log_loss", "Log loss")):
        a, b = before[key]["mean"], after[key]["mean"]
        if key == "log_loss":
            rows.append([text, f"{a:.4f}", f"{b:.4f}", f"{b - a:+.4f}"])
        else:
            rows.append([text, say.pct(a), say.pct(b), f"{(b - a) * 100:+.2f} points"])
    s += [KeepTogether([Paragraph(f"6.3 {best} before and after balancing", H2), _table(rows)]),
          Spacer(1, 8),
          _table([["Digit"] + [str(i) for i in range(10)],
                  ["Recall before"] + [f"{v * 100:.1f}" for v in before["per_class_recall"]],
                  ["Recall after"] + [f"{v * 100:.1f}" for v in after["per_class_recall"]]],
                 [WIDTH * 0.2] + [WIDTH * 0.08] * 10),
          Spacer(1, 6), _p(say.balance_effect(study))]

    # 7 --------------------------------------------------------------------
    ranked = sorted(CORE, key=lambda n: -cv[n]["accuracy"]["mean"])
    forest, tree = cv["Random Forest"]["accuracy"]["mean"], cv["Decision Tree"]["accuracy"]["mean"]
    s += [Paragraph("7. Discussion and conclusions", H1),
          _p("Ranking by 5-fold accuracy: " + ", ".join(
              f"{n} ({say.pct(cv[n]['accuracy']['mean'])})" for n in ranked) + "."),
          _p("How the results relate to the way each model works: KNN compares whole images, and "
             "images of the same digit tend to lie close together. A Random Forest averages many "
             f"different trees, which lifts accuracy from {say.pct(tree)} for a single tree to "
             f"{say.pct(forest)}. Logistic Regression is limited to linear boundaries. Naive Bayes "
             "ignores the strong dependence between neighbouring pixels. A single Decision Tree "
             "tests one pixel at a time, which is a weak description of a shape."),
          _p("Test log loss, lowest first: " + ", ".join(
              f"{n} {test[n]['log_loss']:.3f}" for n in sorted(CORE, key=lambda n: test[n]["log_loss"])) +
             ". Log loss judges the probabilities, not only the predicted digit. A deep tree's leaves "
             "hold very few classes, so it often gives the true digit a probability of 0, which is why "
             "a single tree scores so badly on this measure."),
          Paragraph(f"<b>Conclusion.</b> {best} is the model we select.", BODY),
          _p(say.best_reason(study)),
          KeepTogether([Paragraph("Preventing data leakage", H2),
          _p("Constant-pixel removal, PCA and SMOTE are pipeline steps, refitted on the training "
             "part of every fold. Scaling divides by the constant 255 and learns nothing. "
             "Hyperparameters and the best model were chosen from cross-validation on the training "
             "set; the test set was used only for the final evaluation.")]),
          KeepTogether([Paragraph("Limitations", H2),
          _p("MNIST digits are centred and size-normalised, so these scores overestimate what to "
             "expect on arbitrary handwriting, including drawings made in the app. PCA size, forest "
             "size and the other fixed settings were not tuned. Each hyperparameter was tuned on its "
             "own, and the same folds were used to select values and to report cross-validation "
             "scores, so those scores are slightly optimistic; the test results are not affected.")])]
    board = sorted(study["leaderboard"], key=lambda r: -r[2])
    s += [KeepTogether([
        Paragraph("Appendix: every voter in the application (test accuracy)", H2),
        _p(f"The app also offers extra models and voting ensembles. The extra models are trained on "
           f"{study['n_extra']:,} images and not tuned, so they are not part of the comparison above."),
        _table([["Voter", "Type", "Trained on", "Test accuracy"]] +
               [[n, kind, ("-" if kind == "Ensemble" else
                           f"{d['n_train'] if n in CORE else study['n_extra']:,}"), say.pct(a)]
                for n, kind, a in board], [WIDTH * 0.4, WIDTH * 0.2, WIDTH * 0.2, WIDTH * 0.2])])]

    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.7 * cm,
                            title="Handwritten Digit Classification - Documentation")
    doc.quick = study["quick"]
    doc.build(s, onFirstPage=_page_number, onLaterPages=_page_number)


def _img(path, width=WIDTH):
    """Loads an already-rendered PNG chart at the requested width while preserving aspect ratio."""
    from PIL import Image as Picture

    with Picture.open(path) as im:
        ratio = im.height / im.width
    return Image(str(path), width=width, height=width * ratio)


def build_phase2(p2, pdf_path):
    """Builds the complete Phase 2 Unsupervised Clustering Report PDF."""
    from pathlib import Path

    charts = Path(p2["charts_dir"])
    q = p2["data"]["quality"]
    km = p2["kmeans"]
    ag = p2["agglomerative"]
    comp = p2["comparison"]
    s = []

    # Title page / executive header ----------------------------------------
    s += [
        Paragraph("Unsupervised Handwritten Digit Clustering", TITLE),
        _p("NumNum ... Who is there? — Machine Learning, Fall 2026, Project Phase 2", CENTER),
        _p("Future University in Egypt — Faculty of Computers and Information Technology", CENTER),
        _p("Team members: " + (", ".join(config.TEAM_MEMBERS) or "_" * 45), CENTER),
        _p(f"Report generated on {p2['date']}", CENTER),
        Spacer(1, 10),
        _p(f"In Phase 2, we continue working with the MNIST handwritten digits dataset from Phase 1, "
           f"but completely exclude the target/class column to perform strictly unsupervised clustering "
           f"using pixel features only. We evaluate K-Means Clustering (selected K = {km['selected_k']}, "
           f"Silhouette = {km['silhouette']:.4f}) and Agglomerative Clustering across four linkage "
           f"methods (selected {ag['selected_linkage'].title()} linkage, cutoff = {ag['selected_cutoff']:.2f}, "
           f"K = {ag['selected_k']}, Silhouette = {ag['silhouette']:.4f}). Overall, "
           f"{comp['winner']} produced the more meaningful clustering results."),
    ]

    # Section 1: Data Preparation ------------------------------------------
    s += [
        Paragraph("1. Objective & Unsupervised Data Preparation", H1),
        _p(f"Source: {p2['data']['source']} ({p2['data']['loaded_from']}). "
           "Target exclusion rule: the digit label column (y) was removed immediately upon loading "
           "and was never used during cleaning, sampling, scaling, PCA, clustering, or evaluation."),
        KeepTogether([
            Paragraph("1.1 Data quality checks (features only)", H2),
            _table([["Check", "Result"]] + [list(r) for r in say.phase2_quality_rows(p2)],
                   [WIDTH * 0.52, WIDTH * 0.48]),
        ]),
        Spacer(1, 6),
        KeepTogether([
            Paragraph("1.2 Preprocessing pipeline", H2),
            _table([["Step", "Explanation & Justification"]] +
                   [list(r) for r in say.phase2_preprocessing_rows(p2)],
                   [WIDTH * 0.32, WIDTH * 0.68]),
        ]),
    ]

    # Section 2: K-Means Clustering ----------------------------------------
    km_rows = [["K", "Inertia (SSE)", "Silhouette Score", "Min Cluster", "Max Cluster", "Balance Ratio"]]
    km_bold = None
    for idx, e in enumerate(km["experiments"]):
        if e["k"] == km["selected_k"]:
            km_bold = idx
        km_rows.append([
            str(e["k"]),
            f"{e['inertia']:,.1f}",
            f"{e['silhouette']:.4f}",
            f"{e['min_cluster']:,}",
            f"{e['max_cluster']:,}",
            f"{e['balance_ratio']:.2f}x",
        ])

    s += [
        PageBreak(),
        Paragraph("2. K-Means Clustering", H1),
        _p("K-Means partitions the unlabeled PCA-scaled feature space into K spherical clusters by "
           "minimizing within-cluster sum of squared distances (inertia). We experimented with "
           f"K = {km['experiments'][0]['k']} through K = {km['experiments'][-1]['k']} using k-means++ "
           "initialization (10 restarts per K)."),
        _img(charts / "kmeans_elbow_silhouette.png", WIDTH * 0.98),
        _p("Elbow Method (inertia) and Silhouette Score across K = 2..15.", CAPTION),
        KeepTogether([
            Paragraph("2.1 Experiment results across K values", H2),
            _table(km_rows, [WIDTH * 0.10, WIDTH * 0.22, WIDTH * 0.20, WIDTH * 0.16, WIDTH * 0.16, WIDTH * 0.16],
                   bold_row=km_bold),
        ]),
        Spacer(1, 6),
        Paragraph(f"2.2 Selected K = {km['selected_k']} & Cluster Analysis", H2),
        _p(say.phase2_kmeans_analysis(p2)),
        _img(charts / "kmeans_distribution.png", WIDTH * 0.90),
        _p(f"Record distribution across the {km['selected_k']} K-Means clusters.", CAPTION),
        _img(charts / "kmeans_prototypes.png", WIDTH * 0.92),
        _p("Average 28x28 pixel prototype of each K-Means cluster (computed purely from features).", CAPTION),
        _img(charts / "kmeans_pca2d.png", WIDTH * 0.84),
        _p("2D PCA projection of K-Means cluster assignments.", CAPTION),
    ]

    # Section 3: Agglomerative Clustering ----------------------------------
    link_rows = [["Linkage", f"Cutoff (K={ag['selected_k']})", "Silhouette", "Largest Cluster %",
                  "Effective Clusters (>=2%)", "Balanced?"]]
    link_bold = None
    for idx, item in enumerate(ag["linkage_summary"]):
        r = item["at_selected_k"]
        if item["linkage"] == ag["selected_linkage"]:
            link_bold = idx
        link_rows.append([
            item["linkage"].title(),
            f"{r['cutoff']:.2f}",
            f"{r['silhouette']:.4f}",
            f"{r['largest_share'] * 100:.1f}%",
            f"{r['effective_clusters']} / {r['k']}",
            "Yes" if r["balanced"] else "No (imbalanced)",
        ])

    ward_rows = [["K", "Distance Cutoff", "Merge Gap", "Silhouette", "Min / Max Size", "Balanced?"]]
    ward_bold = None
    for idx, r in enumerate(ag["experiments_by_linkage"][ag["selected_linkage"]]):
        if r["k"] == ag["selected_k"]:
            ward_bold = idx
        ward_rows.append([
            str(r["k"]),
            f"{r['cutoff']:.2f}",
            f"{r['merge_gap']:.2f}",
            f"{r['silhouette']:.4f}",
            f"{r['min_cluster']:,} / {r['max_cluster']:,}",
            "Yes" if r["balanced"] else "No",
        ])

    s += [
        PageBreak(),
        Paragraph("3. Agglomerative Hierarchical Clustering", H1),
        _p("Agglomerative Clustering starts with each record as its own cluster and iteratively merges "
           "the closest pair according to a linkage criterion. We tested all four practical-lab linkage "
           "methods: Ward, Complete, Average, and Single across multiple cluster counts and dendrogram "
           "distance thresholds."),
        _img(charts / "agglom_dendrogram.png", WIDTH * 0.98),
        _p(f"Truncated dendrogram ({ag['selected_linkage'].title()} linkage) with horizontal distance "
           f"cutoff at {ag['selected_cutoff']:.2f} yielding K = {ag['selected_k']} clusters.", CAPTION),
        _img(charts / "agglom_linkage_comparison.png", WIDTH * 0.96),
        _p("Silhouette Score vs. Largest-Cluster Share across all four linkage methods. High raw "
           "Silhouette with >90% records in one cluster indicates degenerate outlier splitting.", CAPTION),
        KeepTogether([
            Paragraph(f"3.1 Linkage method comparison (at K = {ag['selected_k']})", H2),
            _table(link_rows, [WIDTH * 0.14, WIDTH * 0.16, WIDTH * 0.14, WIDTH * 0.18, WIDTH * 0.22, WIDTH * 0.16],
                   bold_row=link_bold),
        ]),
        Spacer(1, 6),
        KeepTogether([
            Paragraph(f"3.2 Cutoff & cluster-count experiments ({ag['selected_linkage'].title()} linkage)", H2),
            _table(ward_rows, [WIDTH * 0.10, WIDTH * 0.18, WIDTH * 0.14, WIDTH * 0.16, WIDTH * 0.24, WIDTH * 0.18],
                   bold_row=ward_bold),
        ]),
        Spacer(1, 6),
        Paragraph("3.3 Configuration selection & cluster analysis", H2),
        _p(say.phase2_agglom_analysis(p2)),
        _img(charts / "agglom_distribution.png", WIDTH * 0.90),
        _p(f"Record distribution across the {ag['selected_k']} Agglomerative ({ag['selected_linkage'].title()}) clusters.", CAPTION),
        _img(charts / "agglom_prototypes.png", WIDTH * 0.92),
        _p("Average 28x28 pixel prototype of each Agglomerative cluster (features only).", CAPTION),
        _img(charts / "agglom_pca2d.png", WIDTH * 0.84),
        _p("2D PCA projection of Agglomerative cluster assignments.", CAPTION),
    ]

    # Section 4: Comparison & Analysis -------------------------------------
    comp_table = [
        ["Criterion", "K-Means Clustering", "Agglomerative Clustering"],
        ["Selected number of clusters (K)", str(comp["kmeans_k"]), str(comp["agglom_k"])],
        ["Linkage method & cutoff", "N/A (centroid-based)",
         f"{comp['agglom_linkage'].title()} (cutoff = {comp['agglom_cutoff']:.2f})"],
        ["Silhouette Score", f"{comp['kmeans_silhouette']:.4f}", f"{comp['agglom_silhouette']:.4f}"],
        ["Smallest / Largest cluster",
         f"{comp['kmeans_min_max'][0]:,} / {comp['kmeans_min_max'][1]:,}",
         f"{comp['agglom_min_max'][0]:,} / {comp['agglom_min_max'][1]:,}"],
        ["Balance ratio (max / min)", f"{comp['kmeans_balance_ratio']:.2f}x", f"{comp['agglom_balance_ratio']:.2f}x"],
        ["New-record assignment", "Direct model.predict()", "Nearest scaled training centroid"],
    ]

    s += [
        PageBreak(),
        Paragraph("4. Comparison and Analysis", H1),
        _img(charts / "comparison_overview.png", WIDTH * 0.92),
        _p("Side-by-side comparison of Silhouette Score and cluster size balance.", CAPTION),
        KeepTogether([
            Paragraph("4.1 Summary comparison table", H2),
            _table(comp_table, [WIDTH * 0.34, WIDTH * 0.33, WIDTH * 0.33]),
        ]),
        Spacer(1, 6),
        KeepTogether([
            Paragraph("4.2 Key observations", H2),
            _table([["Aspect", "Observation"]] + [list(r) for r in say.phase2_comparison_observations(p2)],
                   [WIDTH * 0.28, WIDTH * 0.72]),
        ]),
        Spacer(1, 8),
        Paragraph(f"4.3 Conclusion: {comp['winner']}", H2),
        _p(comp["justification"]),
        Spacer(1, 8),
        KeepTogether([
            Paragraph("5. Bonus Deliverables Summary", H1),
            _p("1. Modular per-algorithm architecture: every Phase 1 classifier and Phase 2 clustering "
               "algorithm is isolated in its own file under algorithms/."),
            _p("2. Exported .joblib models: artifacts/best_classifier.joblib (Phase 1 best classifier "
               "with preprocessing) and artifacts/best_clustering.joblib (Phase 2 best clustering model, "
               "preprocessing pipeline, original & scaled training records, cluster labels, and centroids)."),
            _p("3. Interactive Streamlit GUI (streamlit_app.py): loads both .joblib files without "
               "retraining, supports CSV upload and slider-based individual records for both phases, "
               "displays predicted classes with probabilities, assigned clusters, visualizations, and the "
               "5 nearest training records from the assigned cluster."),
        ]),
    ]

    doc = SimpleDocTemplate(
        str(pdf_path), pagesize=A4,
        leftMargin=1.8 * cm, rightMargin=1.8 * cm,
        topMargin=1.6 * cm, bottomMargin=1.7 * cm,
        title="NumNum Phase 2 - Unsupervised Clustering Report",
    )
    doc.quick = False
    doc.build(s, onFirstPage=_page_number, onLaterPages=_page_number)
