"""Trains the whole project: data checks, tuning, evaluation, class balance, extra models.

    python study.py              run it (skipped if the results are already up to date)
    python study.py --retrain    force a new run
    python study.py --quick      fast trial on a few thousand images (separate output folder)

app.py calls this automatically, so running it by hand is optional.
Finished steps are saved, so if a run is interrupted, running it again continues it.
"""
import argparse
import hashlib
import json
import shutil
import time
import warnings
from collections import Counter
from datetime import date

import joblib
import numpy as np
import sklearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, confusion_matrix, log_loss,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_validate

import config
import data
import models

warnings.filterwarnings("ignore", category=UserWarning)

METRICS = ("accuracy", "log_loss", "precision", "recall", "f1")
CLASSES = np.arange(10)


def signature(quick):
    """Changes whenever a setting, the code that trains, or the library version changes."""
    code = "".join((config.ROOT / f).read_text(encoding="utf-8") for f in ("data.py", "models.py", "study.py"))
    settings = [config.SEED, config.N_FOLDS, config.KNN_K_VALUES, config.TREE_DEPTHS,
                config.FOREST_DEPTHS, config.PCA_COMPONENTS, config.FOREST_TREES,
                config.LOGREG_MAX_ITER, config.N_EXTRA, config.IMBALANCE_LIMIT,
                config.QUICK_ROWS if quick else None, sklearn.__version__]
    return hashlib.sha256((json.dumps(settings) + code).encode()).hexdigest()[:16]


class Steps:
    """Saves every finished step, so an interrupted run continues where it stopped."""

    def __init__(self, folder):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def __call__(self, key, compute):
        path = self.folder / (key.replace(" ", "_").replace("(", "").replace(")", "") + ".joblib")
        if path.exists():
            return joblib.load(path)
        result = compute()
        partial = path.with_suffix(".partial")
        joblib.dump(result, partial, compress=1)
        partial.replace(path)  # a half-written file is never mistaken for a finished step
        return result


def scores(y_true, probs):
    """The five single-number metrics (precision, recall and F1 are macro averages)."""
    pred = probs.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, pred, labels=CLASSES, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "log_loss": float(log_loss(y_true, probs, labels=CLASSES)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def cross_validate_model(model, X, y, folds):
    """All metrics on every fold; the model (with all its steps) is refitted each time."""
    per_fold, recalls, seconds = [], [], []
    for train, valid in folds.split(X, y):
        start = time.time()
        fitted = clone(model).fit(X[train], y[train])
        probs = fitted.predict_proba(X[valid])
        seconds.append(time.time() - start)
        per_fold.append(scores(y[valid], probs))
        recalls.append(precision_recall_fscore_support(
            y[valid], probs.argmax(axis=1), labels=CLASSES, zero_division=0)[1])
    result = {m: {"mean": float(np.mean([f[m] for f in per_fold])),
                  "std": float(np.std([f[m] for f in per_fold])),
                  "folds": [f[m] for f in per_fold]} for m in METRICS}
    result["per_class_recall"] = np.mean(recalls, axis=0).tolist()
    result["seconds_per_fold"] = float(np.mean(seconds))
    return result


def tune(name, parameter, values, build, X, y, folds, log, step, with_train_score, fold_jobs=1):
    """5-fold cross-validated accuracy for every value of one hyperparameter."""
    mean, std, train_mean = [], [], []
    for value in values:
        start = time.time()
        res = step(f"tune_{name}_{value}", lambda: cross_validate(
            build(value), X, y, cv=folds, scoring="accuracy", n_jobs=fold_jobs,
            return_train_score=with_train_score, error_score="raise"))
        mean.append(float(res["test_score"].mean()))
        std.append(float(res["test_score"].std()))
        if with_train_score:
            train_mean.append(float(res["train_score"].mean()))
        log(f"  {name}  {parameter}={value}:  {mean[-1]:.4f}  ({time.time() - start:.0f}s)")
    best = int(np.argmax(mean))
    return {"parameter": parameter, "values": values, "mean": mean, "std": std,
            "train": train_mean or None, "best_index": best, "best": values[best]}


def evaluate_on_test(model, X_test, y_test):
    start = time.time()
    probs = model.predict_proba(X_test)
    seconds = time.time() - start
    pred = probs.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, pred, labels=CLASSES, zero_division=0)
    return {**scores(y_test, probs),
            "confusion": confusion_matrix(y_test, pred, labels=CLASSES).tolist(),
            "per_class": {"precision": precision.tolist(), "recall": recall.tolist(),
                          "f1": f1.tolist(), "support": support.tolist()},
            "predict_seconds": float(seconds)}, probs


def balance_study(name, model, before, X, y, folds, log):
    """Class distribution, the decision, and SMOTE before/after on the best model."""
    counts = data.class_counts(y)
    ratio = max(counts) / min(counts)
    log(f"Class balance: largest/smallest = {ratio:.2f}; comparing {name} with and without SMOTE")
    steps = clone(model).steps
    # SMOTE sits right before the classifier; imblearn applies it while fitting only,
    # so every validation fold keeps its original distribution.
    balanced = ImbalancedPipeline(steps[:-1] + [("smote", SMOTE(random_state=config.SEED)), steps[-1]])
    after = cross_validate_model(balanced, X, y, folds)
    train, valid = next(folds.split(X, y))
    _, y_resampled = SMOTE(random_state=config.SEED).fit_resample(X[train], y[train])
    return {
        "technique": "SMOTE",
        "model": name,
        "ratio": float(ratio),
        "needed": bool(ratio > config.IMBALANCE_LIMIT),
        "limit": config.IMBALANCE_LIMIT,
        "before": before,
        "after": after,
        "fold1_train_before": data.class_counts(y[train]),
        "fold1_train_after": data.class_counts(y_resampled),
        "fold1_validation": data.class_counts(y[valid]),
    }


def ensembles(probs_by):
    """Predictions of the four voting rules the app offers."""
    preds = np.array([p.argmax(axis=1) for p in probs_by.values()])
    hard = np.array([Counter(col).most_common(1)[0][0] for col in preds.T])

    def soft(names):
        return np.mean([probs_by[n] for n in names], axis=0).argmax(axis=1)

    supervised = [n for n in probs_by if n not in models.UNSUPERVISED]
    return [("Hard voting (all)", hard),
            ("Soft voting (all)", soft(list(probs_by))),
            ("Soft voting (supervised only)", soft(supervised)),
            ("Soft voting (unsupervised only)", soft(list(models.UNSUPERVISED)))]


def run(quick=False, log=print, fresh=False):
    started = time.time()
    folder, study_file, model_file, _ = config.paths(quick)
    folder.mkdir(exist_ok=True)
    sign = signature(quick)
    steps_root = folder / "steps"
    if steps_root.exists():
        for old in steps_root.iterdir():
            if fresh or old.name != sign:
                shutil.rmtree(old)
    step = Steps(steps_root / sign)

    # 1. data -------------------------------------------------------------
    X_train, y_train, X_test, y_test, loaded_from = data.load_mnist()
    if quick:
        keep = np.random.RandomState(config.SEED).permutation(len(X_train))[: config.QUICK_ROWS]
        X_train, y_train, X_test, y_test = X_train[keep], y_train[keep], X_test[:2000], y_test[:2000]
    log("Exploring and cleaning the data...")
    exploration = data.explore(X_train, y_train, X_test, y_test)
    X_train, y_train, X_test, y_test, removed = data.clean(X_train, y_train, X_test, y_test)

    mean_images = [(X_train[y_train == d].mean(axis=0) / 255.0).round(3).tolist() for d in range(10)]
    samples = [(X_train[np.flatnonzero(y_train == d)[:8]] / 255.0).round(3).tolist() for d in range(10)]
    X, y = data.preprocess(X_train), y_train
    Xt, yt = data.preprocess(X_test), y_test
    del X_train, X_test

    pca = PCA(config.PCA_COMPONENTS, random_state=config.SEED).fit(X)
    study = {
        "signature": sign,
        "quick": quick,
        "date": date.today().isoformat(),
        "sklearn": sklearn.__version__,
        "data": {
            "source": data.SOURCE,
            "loaded_from": loaded_from,
            "exploration": exploration,
            "removed": removed,
            "n_train": len(X),
            "n_test": len(Xt),
            "class_train": data.class_counts(y),
            "class_test": data.class_counts(yt),
            "pca_components": config.PCA_COMPONENTS,
            "pca_variance": float(pca.explained_variance_ratio_.sum()),
            "mean_images": mean_images,
            "samples": samples,
        },
    }
    folds = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)

    # 2. hyperparameters (training data only; the test set is not touched) -----
    log("Choosing hyperparameters with 5-fold cross-validation...")
    study["tuning"] = {
        "KNN": tune("KNN", "K", config.KNN_K_VALUES, models.knn, X, y, folds, log, step, False),
        "Decision Tree": tune("Decision Tree", "max_depth", config.TREE_DEPTHS, models.decision_tree,
                              X, y, folds, log, step, True, fold_jobs=-1),
        "Random Forest": tune("Random Forest", "max_depth", config.FOREST_DEPTHS, models.random_forest,
                              X, y, folds, log, step, True),
    }
    log("Comparing Naive Bayes variants...")
    variant_scores = {}
    for variant in models.NB_VARIANTS:
        res = step(f"nb_{variant}", lambda: cross_validate(
            models.naive_bayes(variant), X, y, cv=folds, scoring="accuracy", error_score="raise"))
        variant_scores[variant] = {"mean": float(res["test_score"].mean()),
                                   "std": float(res["test_score"].std())}
        log(f"  {variant}: {variant_scores[variant]['mean']:.4f}")
    variant = max(variant_scores, key=lambda v: variant_scores[v]["mean"])
    study["nb"] = {"scores": variant_scores, "best": variant}

    chosen = {
        "Logistic Regression": models.logistic_regression(),
        "KNN": models.knn(study["tuning"]["KNN"]["best"]),
        "Naive Bayes": models.naive_bayes(variant),
        "Decision Tree": models.decision_tree(study["tuning"]["Decision Tree"]["best"]),
        "Random Forest": models.random_forest(study["tuning"]["Random Forest"]["best"]),
    }

    # 3. evaluation --------------------------------------------------------
    study["cv"], study["test"] = {}, {}
    fitted, probs_by = {}, {}
    for name in models.CORE:
        log(f"Evaluating {name}...")
        study["cv"][name] = step(f"cv_{name}", lambda: cross_validate_model(chosen[name], X, y, folds))

        def final_fit(name=name):
            model = clone(chosen[name]).fit(X, y)
            return (model, *evaluate_on_test(model, Xt, yt))

        fitted[name], study["test"][name], probs_by[name] = step(f"final_{name}", final_fit)
        log(f"  CV accuracy {study['cv'][name]['accuracy']['mean']:.4f}, "
            f"test accuracy {study['test'][name]['accuracy']:.4f}")
    study["logreg_iterations"] = int(fitted["Logistic Regression"][-1].n_iter_.max())
    # chosen on cross-validation, so the test set stays an unbiased final check
    best = max(models.CORE, key=lambda n: study["cv"][n]["accuracy"]["mean"])
    study["best_model"] = best

    # 4. class balance ----------------------------------------------------
    study["balance"] = step("balance", lambda: balance_study(
        best, chosen[best], study["cv"][best], X, y, folds, log))

    # 5. extra models used by the app -------------------------------------
    subset = np.random.RandomState(config.SEED).permutation(len(X))[: config.N_EXTRA]
    for name, model in models.extra_models().items():
        log(f"Training extra model {name}...")
        def train_extra(model=model):
            model.fit(X[subset], y[subset])
            return model, model.predict_proba(Xt)

        fitted[name], probs_by[name] = step(f"extra_{name}", train_extra)
    board = []
    for name, probs in probs_by.items():
        kind = "Unsupervised" if name in models.UNSUPERVISED else "Supervised"
        board.append((name, kind, float((probs.argmax(axis=1) == yt).mean())))
    board += [(name, "Ensemble", float((pred == yt).mean())) for name, pred in ensembles(probs_by)]
    study["leaderboard"] = board
    study["n_extra"] = len(subset)
    study["minutes"] = round((time.time() - started) / 60, 1)

    pca2 = PCA(2, random_state=config.SEED).fit(X[subset])
    joblib.dump({"signature": study["signature"], "models": fitted, "pca2": pca2,
                 "map_xy": pca2.transform(X[subset[:2500]]), "map_y": y[subset[:2500]]},
                model_file, compress=3)
    study_file.write_text(json.dumps(study), encoding="utf-8")
    shutil.rmtree(steps_root, ignore_errors=True)  # everything is in the two result files now
    log(f"Finished in {study['minutes']} minutes. Results are in {folder}")
    return study


def load_or_run(quick=False, retrain=False, log=print):
    """Returns (phase1_study, phase1_bundle), ensuring Phase 2 clustering & exports are ready."""
    import phase2_clustering
    import report

    _, study_file, model_file, pdf = config.paths(quick)
    study = None
    if not retrain and study_file.exists() and model_file.exists():
        study = json.loads(study_file.read_text(encoding="utf-8"))
        # Preserve cached Phase 1 models when refactoring into algorithms/ unless --retrain is passed
    if study is None:
        study = run(quick, log, fresh=retrain)
    phase2_study = phase2_clustering.run_phase2(recompute=retrain, build_pdf=False, log=log)
    report.build_phase2(phase2_study, pdf)
    log(f"Documentation written to {pdf}")
    return study, joblib.load(model_file)


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--quick", action="store_true", help="fast trial run on a few thousand images")
    parser.add_argument("--retrain", action="store_true", help="ignore saved results")
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments("Train and evaluate the digit recognition project.")
    load_or_run(args.quick, args.retrain)
