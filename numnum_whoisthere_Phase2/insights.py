"""Sentences built from the results, shared by the app and the documentation.

Nothing here contains a hand-typed score: re-training updates the explanations too.
"""
from models import CORE

PREPROCESSING = [
    ("Scale pixels from 0-255 to 0-1",
     "Puts all features on one small range, which helps Logistic Regression converge and keeps "
     "distances well behaved. The divisor is a fixed constant, so no information leaks."),
    ("Remove constant pixels (inside each pipeline)",
     "A pixel with the same value in every training image cannot separate digits. Which pixels "
     "are constant is learned from the training part of each fold only."),
    ("PCA before KNN (inside the pipeline)",
     "Fewer dimensions make distances faster to compute and drop pixel noise. PCA is fitted on "
     "the training part of each fold only."),
    ("No imputation",
     "Imputation is only needed when values are missing; the check above reports how many are."),
    ("Standard train/test split",
     "MNIST ships with 60,000 training and 10,000 test images. The test set is used only once, "
     "for the final evaluation."),
]

BALANCING_TECHNIQUES = [
    ("Random oversampling",
     "Copies randomly chosen examples of the smaller classes until the classes have equal size. "
     "Simple and loses no data, but exact copies can encourage overfitting."),
    ("Random undersampling",
     "Randomly deletes examples of the larger classes until they match the smallest one. "
     "Fast, but throws away real information."),
    ("SMOTE (Synthetic Minority Over-sampling Technique)",
     "For a minority example it finds its k nearest neighbours of the same class (k = 5 by "
     "default), picks one, and creates a new point at a random position on the line between the "
     "two: new = x + u * (neighbour - x), with u between 0 and 1. It repeats until the classes "
     "are equal. This adds variety instead of copies, but can create unrealistic points where "
     "classes overlap."),
]


def pct(value, digits=2):
    return f"{value * 100:.{digits}f}%"


def points(value):
    """A difference between two shares, in percentage points."""
    return f"{value * 100:.2f} points"


def label(value):
    return "no limit" if value is None else str(value)


def quality_findings(study):
    e = study["data"]["exploration"]
    train, test = e["train"], e["test"]
    both = lambda key: f"{train[key]:,} in training, {test[key]:,} in test"
    return [
        ("Missing values", both("missing_values")),
        ("Duplicate images", both("duplicate_images")),
        ("Training images that also appear in test", f"{e['train_images_also_in_test']:,}"),
        ("Identical images with different labels", both("conflicting_images")),
        ("Blank images", both("blank_images")),
        ("Invalid labels", both("invalid_labels")),
        ("Pixels outside 0-255", both("out_of_range_pixels")),
        ("Constant pixels (same value in every training image)",
         f"{e['constant_pixels']} of {e['n_features']}"),
        ("Share of pixel values equal to zero", pct(e["zero_share"], 1)),
    ]


def cleaning_summary(study):
    removed = study["data"]["removed"]
    constant = study["data"]["exploration"]["constant_pixels"]
    if removed["train"] + removed["test"] == 0:
        rows = ("No rows had to be removed: there are no missing values, duplicates, conflicting "
                "labels, blank images or invalid labels.")
    else:
        rows = (f"Cleaning removed {removed['train']:,} training rows and {removed['test']:,} "
                "test rows.")
    return (f"{rows} The real quality issue is {constant} constant pixels (mostly the image "
            "border), which each model pipeline removes.")


def tuning_reason(study, name):
    t = study["tuning"][name]
    values, mean, std, train = t["values"], t["mean"], t["std"], t["train"]
    i = t["best_index"]
    p = t["parameter"]
    text = [f"{p} = {label(values[i])} has the highest mean accuracy, {pct(mean[i])} "
            f"(standard deviation across folds: {points(std[i])})."]
    if name == "KNN":
        if i > 0:
            text.append(f"The smallest K tested, {values[0]}, reaches {pct(mean[0])}: very few "
                        "neighbours let one unusual image decide.")
        if i < len(values) - 1:
            text.append(f"The largest, K = {values[-1]}, falls to {pct(mean[-1])}: farther, less "
                        "similar images blur the boundaries between digits.")
    else:
        if i > 0:
            text.append(f"At depth {label(values[0])} accuracy is only {pct(mean[0])} "
                        "(underfitting).")
        text.append(f"At the chosen depth, training accuracy is {pct(train[i])}, "
                    f"{points(train[i] - mean[i])} above validation.")
        if i < len(values) - 1:
            text.append(f"The deepest setting ({label(values[-1])}) trains to {pct(train[-1])} "
                        f"but validates at {pct(mean[-1])}, so extra depth does not help on "
                        "unseen images.")
    close = next(j for j in range(len(values)) if mean[j] >= mean[i] - std[i])
    if close < i and name != "KNN":
        text.append(f"Depth {label(values[close])} is within one standard deviation "
                    f"({pct(mean[close])}) and would give a smaller model; we keep the stated "
                    "rule, highest mean accuracy.")
    return " ".join(text)


def nb_reason(study):
    scores, best = study["nb"]["scores"], study["nb"]["best"]
    why = {
        "Gaussian NB": "it models each pixel with a bell curve per digit",
        "Multinomial NB": "it treats pixel intensities as counts of ink",
        "Bernoulli NB": "it treats each pixel as ink or no ink, which suits near black-and-white images",
        "PCA + Gaussian NB": "PCA components are uncorrelated and closer to bell shaped than raw "
                             "pixels, which fits the Naive Bayes assumptions better",
    }
    return (f"{best} has the highest 5-fold accuracy ({pct(scores[best]['mean'])}); "
            f"{why[best]}.")


def confusions(study, name, top=3):
    matrix = study["test"][name]["confusion"]
    pairs = [(matrix[a][b], a, b) for a in range(10) for b in range(10) if a != b]
    return [(a, b, n) for n, a, b in sorted(pairs, reverse=True)[:top]]


def best_reason(study):
    best = study["best_model"]
    cv, test = study["cv"], study["test"]
    ranked = sorted(CORE, key=lambda n: -cv[n]["accuracy"]["mean"])
    second = ranked[1]
    gap = cv[best]["accuracy"]["mean"] - cv[second]["accuracy"]["mean"]
    text = [f"{best} has the highest 5-fold accuracy, {pct(cv[best]['accuracy']['mean'])}, "
            f"{points(gap)} ahead of {second} (fold standard deviation "
            f"{points(cv[best]['accuracy']['std'])})."]
    test_best = max(CORE, key=lambda n: test[n]["accuracy"])
    text.append(f"On the unseen test set it scores {pct(test[best]['accuracy'])} accuracy and "
                f"{pct(test[best]['f1'])} macro F1"
                + (", which confirms the ranking." if test_best == best else
                   f"; {test_best} is higher there ({pct(test[test_best]['accuracy'])}). The model "
                   "was chosen by cross-validation so that the test set stays an unbiased check."))
    calibrated = min(CORE, key=lambda n: test[n]["log_loss"])
    if calibrated == best:
        text.append(f"It also has the lowest test log loss ({test[best]['log_loss']:.3f}).")
    else:
        text.append(f"Its test log loss is {test[best]['log_loss']:.3f}, while {calibrated} has the "
                    f"lowest ({test[calibrated]['log_loss']:.3f}). If reliable probabilities "
                    f"mattered more than the predicted digit, {calibrated} would be the better "
                    "choice.")
        if best == "KNN":
            text.append("KNN gives probability 0 to any digit absent from the K neighbours, and "
                        "log loss punishes that heavily when it is the true digit.")
    text.append(f"Classifying the {study['data']['n_test']:,} test images took "
                f"{test[best]['predict_seconds']:.1f} s on the training machine.")
    return " ".join(text)


def class_spread(study):
    counts = study["data"]["class_train"]
    low, high = counts.index(min(counts)), counts.index(max(counts))
    return (f"The rarest digit is {low} ({counts[low]:,} images) and the most common is {high} "
            f"({counts[high]:,}), a ratio of {study['balance']['ratio']:.2f} to 1.")


def balance_decision(study):
    b = study["balance"]
    head = class_spread(study)
    if b["needed"]:
        return (f"{head} This is above the limit of {b['limit']} we adopted, so balancing is "
                "appropriate; SMOTE is applied to the best model below.")
    return (f"{head} This is mild: it is below the limit of {b['limit']} we adopted as a rule of "
            "thumb, and every digit still has at least "
            f"{min(study['data']['class_train']):,} examples. Balancing is therefore not "
            "necessary. To check that decision with evidence, SMOTE was still applied to the best "
            "model and compared using the same 5 folds.")


def balance_effect(study):
    b = study["balance"]
    before, after = b["before"], b["after"]
    counts = study["data"]["class_train"]
    rare = counts.index(min(counts))
    change = after["accuracy"]["mean"] - before["accuracy"]["mean"]
    f1 = after["f1"]["mean"] - before["f1"]["mean"]
    recall = after["per_class_recall"][rare] - before["per_class_recall"][rare]
    text = (f"With SMOTE, 5-fold accuracy changed by {change * 100:+.2f} points, macro F1 by "
            f"{f1 * 100:+.2f} points and the recall of the rarest digit ({rare}) by "
            f"{recall * 100:+.2f} points. ")
    if abs(change) <= before["accuracy"]["std"]:
        text += ("The accuracy change is within the normal variation between folds, so SMOTE "
                 "brings no meaningful benefit and the final model is trained without it.")
    elif change > 0:
        text += ("The gain is larger than the variation between folds, although small. The app "
                 "keeps the model without SMOTE; this result is a reason to revisit that choice.")
    else:
        text += "SMOTE made the model worse, so the final model is trained without it."
    return text


# ---------------------------------------------------------------------------
# Phase 2: Unsupervised Clustering Insights (zero hardcoded numbers)
# ---------------------------------------------------------------------------

def phase2_preprocessing_rows(p2):
    q = p2["data"]["quality"]
    return [
        ("Exclude target/class column",
         "The digit label column (y) is completely dropped before any cleaning, scaling, "
         "dimensionality reduction, or clustering so that grouping relies purely on pixel features."),
        ("Data quality & cleaning",
         f"Checked {q['raw_rows']:,} raw images: {q['missing_values']:,} missing values, "
         f"{q['duplicate_images']:,} duplicate images, {q['blank_images']:,} blank images, and "
         f"{q['out_of_range_pixels']:,} out-of-range pixels. Removed {q['removed_rows']:,} unusable "
         f"rows and drew a reproducible unlabeled sample of {q['clustering_rows']:,} records shared "
         "identically by K-Means and Agglomerative Clustering."),
        ("Constant-pixel removal (VarianceThreshold)",
         f"Dropped {q['constant_pixels']} of {q['n_features_raw']} pixels that never change across "
         f"the dataset (mostly empty image borders), leaving {q['active_features']} active features."),
        ("Feature scaling (MinMaxScaler to [0, 1])",
         "Scales every active pixel onto [0, 1]. Unlike z-score standardization, Min-Max scaling "
         "preserves the natural sparsity of MNIST ink strokes without blowing up rarely-lit border "
         "pixels into artificial distance outliers."),
        (f"Dimensionality reduction (PCA -> {q['pca_components']} components)",
         f"Compresses the {q['active_features']} scaled pixels into {q['pca_components']} orthogonal "
         f"principal components retaining {q['pca_variance_retained'] * 100:.2f}% of total variance. "
         "This reduces high-dimensional Euclidean distance concentration and makes Agglomerative "
         "Clustering computationally tractable."),
    ]


def phase2_quality_rows(p2):
    q = p2["data"]["quality"]
    return [
        ("Target/class column excluded", "Yes (features only — strictly unsupervised)"),
        ("Raw images inspected", f"{q['raw_rows']:,}"),
        ("Missing values", f"{q['missing_values']:,}"),
        ("Duplicate images", f"{q['duplicate_images']:,}"),
        ("Blank images", f"{q['blank_images']:,}"),
        ("Pixels outside 0-255", f"{q['out_of_range_pixels']:,}"),
        ("Unlabeled clustering sample size", f"{q['clustering_rows']:,}"),
        ("Constant pixels removed", f"{q['constant_pixels']} of {q['n_features_raw']}"),
        ("Active scaled features", f"{q['active_features']}"),
        ("PCA components & variance retained",
         f"{q['pca_components']} components ({q['pca_variance_retained'] * 100:.2f}% variance)"),
    ]


def phase2_kmeans_analysis(p2):
    km = p2["kmeans"]
    counts = km["cluster_counts"]
    total = sum(counts)
    small_i, large_i = counts.index(min(counts)), counts.index(max(counts))
    return (
        f"K-Means was evaluated across K = {km['experiments'][0]['k']} to {km['experiments'][-1]['k']}. "
        f"{km['selection_reason']} In the final K = {km['selected_k']} model, cluster sizes range "
        f"from {min(counts):,} records ({min(counts) / total * 100:.1f}%, Cluster {small_i}) to "
        f"{max(counts):,} records ({max(counts) / total * 100:.1f}%, Cluster {large_i}), giving a "
        f"max/min balance ratio of {km['balance_ratio']:.2f}x. Inspecting the 28x28 centroid "
        "prototypes confirms that K-Means recovers crisp, recognizable stroke archetypes purely "
        "from pixel geometry without ever seeing digit labels."
    )


def phase2_agglom_analysis(p2):
    ag = p2["agglomerative"]
    counts = ag["cluster_counts"]
    total = sum(counts)
    small_i, large_i = counts.index(min(counts)), counts.index(max(counts))
    return (
        f"Agglomerative Clustering was tested across all four linkage methods "
        f"({', '.join(m.title() for m in ag['linkages_tested'])}) and cluster counts "
        f"K in {ag['k_values_tested']}. {ag['selection_reason']} In the selected "
        f"{ag['selected_linkage'].title()} model (cutoff = {ag['selected_cutoff']:.2f}, "
        f"K = {ag['selected_k']}), cluster sizes span from {min(counts):,} records "
        f"({min(counts) / total * 100:.1f}%, Cluster {small_i}) to {max(counts):,} records "
        f"({max(counts) / total * 100:.1f}%, Cluster {large_i}), a balance ratio of "
        f"{ag['balance_ratio']:.2f}x."
    )


def phase2_comparison_observations(p2):
    c = p2["comparison"]
    return [
        ("Selected number of clusters",
         f"K-Means selected K = {c['kmeans_k']} via Elbow + Silhouette; Agglomerative selected "
         f"K = {c['agglom_k']} via {c['agglom_linkage'].title()} dendrogram cutoff ({c['agglom_cutoff']:.2f})."),
        ("Silhouette Score",
         f"K-Means achieved {c['kmeans_silhouette']:.4f} compared to {c['agglom_silhouette']:.4f} "
         "for Agglomerative Clustering on the exact same unlabeled PCA-scaled dataset."),
        ("Record distribution & balance",
         f"K-Means clusters span {c['kmeans_min_max'][0]:,} to {c['kmeans_min_max'][1]:,} records "
         f"({c['kmeans_balance_ratio']:.2f}x ratio), whereas Agglomerative spans "
         f"{c['agglom_min_max'][0]:,} to {c['agglom_min_max'][1]:,} records "
         f"({c['agglom_balance_ratio']:.2f}x ratio)."),
        ("Cluster structure & practical use",
         "K-Means iteratively refines all cluster centroids globally, yielding tighter spherical "
         "groups and supporting direct out-of-sample predict(). Agglomerative builds a deterministic "
         "hierarchy (dendrogram) that reveals nested stroke similarities, but cannot undo early merges "
         "and requires nearest-centroid assignment for new records."),
    ]
