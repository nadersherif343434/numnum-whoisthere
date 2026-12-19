# Codebase Documentation — NumNum ... Who is there?

**Team:** Nader Sherif (20231538), Ahmed Badr (20235622), Hamza Sayed (20232888)  
**Project:** Handwritten Digit Classification (MNIST) — Machine Learning, Fall 2026, Project Phase 1

---

## 1. High-Level Architecture & Data Flow

```text
config.py (central settings & paths)
   │
   ├──► data.py (load MNIST, explore quality, clean, scale 0–1)
   ├──► models.py (scikit-learn pipelines for 5 core + 5 extra models)
   │
   ▼
study.py (orchestrator: 5-fold CV tuning, evaluation, SMOTE balance study, extra models)
   │
   ├──► artifacts/study.json      (all numerical results & metadata)
   ├──► artifacts/models.joblib   (fitted models + 2D PCA map for UI)
   │
   ├──► insights.py ──► report.py ──► documentation.pdf (+ artifacts/charts/*.png)
   │
   └──► app.py (Gradio live drawing web app)
          ├── ui_views.py    (prediction cards, votes, under-the-hood, PCA map, leaderboard)
          ├── ui_study.py    ("How the models were built" tabs: Data, Tuning, Evaluation, Balance)
          ├── ui_content.py  (plain-language algorithm explanations for info modals)
          └── ui_style.py    (palettes, Gradio theme, CSS, browser-side JS)
```

---

## 2. Core Pipeline Files

### `config.py`
Centralizes all hyperparameters, constants, and output paths so changing a setting automatically triggers retraining.

- `ROOT`: Project root directory (`Path(__file__).resolve().parent`).
- `TEAM_MEMBERS`: List of team member names/IDs printed on page 1 of `documentation.pdf`.
- `SEED = 42`, `N_FOLDS = 5`: Global random seed and number of cross-validation folds.
- `KNN_K_VALUES`, `TREE_DEPTHS`, `FOREST_DEPTHS`: Hyperparameter search grids for KNN (`K`), Decision Tree (`max_depth`), and Random Forest (`max_depth`).
- `PCA_COMPONENTS = 50`, `FOREST_TREES = 150`, `LOGREG_MAX_ITER = 300`: Fixed model settings.
- `N_EXTRA`: Subset size (default `20000`, overridable via `N_TRAIN` env var) used to train the extra app models (SVM, MLP, clustering) quickly.
- `IMBALANCE_LIMIT = 1.5`: Largest-to-smallest class ratio threshold used to decide if class balancing is necessary.
- `QUICK_ROWS = 6000`: Subset size when running with `--quick`.
- `paths(quick=False)`: Returns `(folder, study.json, models.joblib, pdf_path)` using `artifacts/` for full runs or `artifacts_quick/` for trial runs.

---

### `data.py`
Handles dataset loading, data quality inspection, cleaning, and constant-divisor scaling.

- `SOURCE`: Citation string for MNIST (`mnist_784` on OpenML).
- `_read_idx(folder, name)`: Parses raw MNIST IDX binary files (supports both uncompressed and `.gz`) for offline loading.
- `load_mnist()`: Loads the standard 60,000 train / 10,000 test split as `float32` pixels (`0–255`) and integer labels (`0–9`). Reads from `MNIST_LOCAL_DIR` if set, otherwise downloads via `sklearn.datasets.fetch_openml("mnist_784")`.
- `_row_keys(X)`: Views each 784-pixel row as a single contiguous byte-key (`np.void`) so duplicate and cross-split image checks run fast in vectorized NumPy.
- `_quality(X, y)`: Computes per-split quality metrics: row count, NaN missing values, duplicate images, conflicting labels (identical images with different labels), blank images, invalid labels (outside `0–9`), and out-of-range pixels (`< 0` or `> 255`).
- `explore(X_train, y_train, X_test, y_test)`: Runs `_quality` on both splits, counts training images that also appear in test, counts constant pixels (`max == min`), and computes the zero-pixel share.
- `_usable_rows(X, y)`: Returns a boolean mask keeping only the first copy of valid, non-blank, non-NaN, non-conflicting images.
- `clean(X_train, y_train, X_test, y_test)`: Filters both splits with `_usable_rows` and removes any training image that also appears in the test set.
- `preprocess(X)`: Scales pixels from `0–255` to `0–1` by dividing by the constant `255.0` (no learned statistics, so zero data leakage).
- `class_counts(y)`: Returns a 10-element list of sample counts per digit `0–9`.

---

### `models.py`
Defines all classification and clustering models as leak-free scikit-learn `Pipeline` objects.

- Constants:
  - `CORE`: `("Logistic Regression", "KNN", "Naive Bayes", "Decision Tree", "Random Forest")`
  - `UNSUPERVISED`: `("K-Means", "Gaussian Mixture", "Agglomerative (Ward)")`
  - `NB_VARIANTS`: `("Gaussian NB", "Multinomial NB", "Bernoulli NB", "PCA + Gaussian NB")`
- `_pipeline(*steps)`: Prepends `("constant", VarianceThreshold())` to every core model so zero-variance border pixels are dropped using training-fold statistics only.
- `logistic_regression()`: `VarianceThreshold` → `LogisticRegression(max_iter=300)`.
- `knn(k)`: `VarianceThreshold` → `PCA(50)` → `KNeighborsClassifier(k, weights="distance")`.
- `naive_bayes(variant)`: Builds one of the 4 Naive Bayes pipelines (`GaussianNB`, `MultinomialNB`, `BernoulliNB(binarize=0.5)`, or `PCA(50) + GaussianNB`).
- `decision_tree(max_depth)`: `VarianceThreshold` → `DecisionTreeClassifier(max_depth=max_depth, random_state=SEED)`.
- `random_forest(max_depth, n_jobs=-1)`: `VarianceThreshold` → `RandomForestClassifier(n_estimators=150, max_depth=max_depth)`.
- `ClusterClassifier`: Custom scikit-learn-compatible wrapper for unsupervised models (`kmeans`, `gmm`, `ward`):
  - `fit(X, y)`: Reduces `X` with 40-component PCA, discovers clusters using pixels only (no labels), then assigns each cluster a smoothed class probability distribution based on the true labels of training points in that cluster.
  - `_sqdist(Z)` / `_responsibilities(Z)`: Computes soft cluster membership probabilities (Gaussian responsibilities for GMM; softmax over negative squared distances for K-Means and Ward).
  - `predict_proba(X)` / `predict(X)`: Multiplies cluster responsibilities by cluster-to-digit probabilities.
  - `prototype(X)`: Reconstructs the closest cluster's centroid back into a 28×28 image for the "Under the hood" UI tab.
- `extra_models()`: Returns the 5 extra app models: `SVM (RBF)` (PCA + calibrated RBF SVC), `Neural Net (MLP)` (128-unit hidden layer), `K-Means` (64 clusters), `Gaussian Mixture` (32 components), and `Agglomerative (Ward)` (40 clusters).

---

### `study.py`
Main training, tuning, evaluation, and checkpointing script. Can be run standalone (`python study.py`) or automatically via `app.py`.

- `signature(quick)`: Computes a SHA-256 hash of `config.py` settings, the source code of `data.py`, `models.py`, `study.py`, and the installed `scikit-learn` version. If anything changes, cached results are invalidated and retrained.
- `Steps`: Atomic per-step disk cache (`artifacts/steps/<signature>/*.joblib`) using `.partial` temporary files so an interrupted run resumes from the last completed step.
- `scores(y_true, probs)`: Computes accuracy, log loss, macro precision, macro recall, and macro F1-score.
- `cross_validate_model(model, X, y, folds)`: Clones and fits `model` on each training fold, evaluates all 5 metrics + per-class recall + runtime on each validation fold, and returns mean/std/per-fold arrays.
- `tune(...)`: Runs 5-fold cross-validation (`scoring="accuracy"`) over every candidate value of a hyperparameter, optionally recording training accuracy (for Decision Tree and Random Forest overfitting curves), and picks the argmax.
- `evaluate_on_test(model, X_test, y_test)`: Evaluates a final fitted model on the unseen test set, returning overall metrics, 10×10 confusion matrix, per-class precision/recall/F1/support, and prediction time.
- `balance_study(name, model, before, X, y, folds, log)`: Computes class imbalance ratio, wraps the best model in an `imblearn.pipeline.Pipeline` with `SMOTE` placed immediately before the classifier (so SMOTE only resamples training folds), and compares 5-fold CV metrics before and after.
- `ensembles(probs_by)`: Evaluates 4 voting ensembles on the test set: Hard voting (all), Soft voting (all), Soft voting (supervised only), and Soft voting (unsupervised only).
- `run(quick=False, log=print, fresh=False)`: Executes the full 5-stage pipeline (Data → Tuning + NB variant selection → CV & Test Evaluation → Class Balance → Extra Models & 2D PCA map) and writes `artifacts/study.json` and `artifacts/models.joblib`.
- `load_or_run(quick=False, retrain=False, log=print)`: Loads cached artifacts if `signature` matches, otherwise calls `run()`, and always regenerates `documentation.pdf` via `report.build()`.
- `arguments(description)`: Parses `--quick` and `--retrain` CLI flags.

---

## 3. Reporting & Explanation Files

### `insights.py`
Generates all data-driven narrative text shared between `documentation.pdf` and the web app's study tabs (no hardcoded scores).

- `PREPROCESSING`, `BALANCING_TECHNIQUES`: Structured tables of preprocessing justifications and balancing technique explanations.
- `pct()`, `points()`, `label()`: Formatting helpers (percentages, percentage-point differences, `None` → `"no limit"`).
- `quality_findings(study)` & `cleaning_summary(study)`: Formats data quality table rows and cleaning conclusion.
- `tuning_reason(study, name)`: Explains why the winning hyperparameter was chosen, citing underfitting/overfitting gaps and fold standard deviation.
- `nb_reason(study)`: Explains why the winning Naive Bayes variant performed best.
- `confusions(study, name, top=3)`: Extracts the top misclassified `(true, predicted, count)` digit pairs from the confusion matrix.
- `best_reason(study)`: Justifies the overall best model by comparing CV accuracy, test accuracy, macro F1, log loss trade-offs, and prediction speed.
- `class_spread(study)`, `balance_decision(study)`, `balance_effect(study)`: Summarizes class imbalance ratio, whether balancing is needed, and the empirical impact of SMOTE.

---

### `report.py`
Builds the 12-page `documentation.pdf` using ReportLab and Matplotlib.

- Chart generators (saved to `artifacts/charts/*.png` at 200 DPI):
  - `_class_chart()`: Bar chart of training class counts.
  - `_digit_grid()`: 10×8 sample digit grid and 2×5 average digit image grid.
  - `_tuning_chart()`: Line + error-bar plots of 5-fold validation accuracy (and training accuracy where available) vs. hyperparameter value, circling the selected value.
  - `_accuracy_chart()`: Horizontal grouped bar chart comparing 5-fold CV vs. test accuracy across all 5 core models.
  - `_confusion_figure()`: 3×2 grid of normalized 10×10 confusion matrix heatmaps for all 5 core models.
- `build(study, pdf_path)`: Assembles the title block (including `config.TEAM_MEMBERS`) and all 7 required sections plus the appendix leaderboard into `documentation.pdf`.

---

## 4. Web Application & UI Files

### `app.py`
Gradio web application where users draw digits and see live predictions from all 10 models.

- `vote(models, x_flat, names)`: Runs `predict_proba` on every selected model and computes both hard voting (majority vote, tie-broken by mean probability) and soft voting (argmax of averaged probabilities).
- `to_gray(img)`: Extracts the composite canvas image and converts RGBA/RGB to grayscale.
- `preprocess_drawing(img)`: Converts a user's canvas drawing into an MNIST-style 28×28 float image (`0–1`): inverts if light background, thresholds ink, crops bounding box, scales longest side to 20px with Lanczos resampling, centers in 28×28, shifts center-of-mass to `(13.5, 13.5)`, and normalizes to `[0, 1]`.
- `algorithm_info(study)`: Injects the tuned `K`, `FOREST_TREES`, and winning Naive Bayes variant into `ALGORITHM_INFO` JSON for the browser modals.
- `build_demo(study, bundle, pdf)`: Constructs the Gradio `Blocks` interface (Sketchpad, model checkboxes, Prediction / Model votes / Under the hood / Leaderboard tabs, "How the models were built" study tabs, and PDF download button) and wires live change events.
- `main()`: Parses CLI args, calls `load_or_run()`, and launches Gradio.

---

### `ui_views.py`
HTML and image builders for the interactive prediction side of `app.py`.

- `tile()`, `pill()`, `message_card()`, `png_uri()`, `data_uri()`: Small UI primitives and base64 PNG encoders.
- `header_html()`, `about_html()`, `algorithm_modal_html()`: Top navigation bar (with palette swatches, dark/light toggle, About modal) and the algorithm info modal.
- `live_card()`, `result_card()`, `votes_card()`: Renders the live prediction strip, hard/soft vote summary + probability bars, and per-model vote rows with info (`i`) buttons.
- `hood_card()`: Shows the preprocessed 28×28 input image and the closest cluster prototypes from the unsupervised models.
- `make_map()`: Renders a 2D PCA scatter plot of 2,500 training digits with the user's current drawing overlaid as a marker.
- `leaderboard_html()`: Renders the test-accuracy leaderboard of all 10 models + 4 voting ensembles.

---

### `ui_study.py`
HTML builders for the **"How the models were built"** section of `app.py`, mirroring `documentation.pdf` interactively in the browser.

- `data_tab(study)`: Dataset stats, quality table, class distribution bars, average digit images, and preprocessing table.
- `_line_chart(t)`: Generates responsive, theme-colored inline SVG line charts with hover tooltips for hyperparameter tuning.
- `tuning_tab(study)`: Tables, SVG charts, and justifications for KNN, Decision Tree, Random Forest, and Naive Bayes variants.
- `evaluation_tab(study)`: 5-fold CV table, test set table, confusion matrices, and best-model justification.
- `balance_tab(study)`: Class imbalance overview, balancing technique cards, Fold 1 before/after counts, and SMOTE comparison table.

---

### `ui_content.py`
Contains `ALGORITHM_INFO` and `NAIVE_BAYES_INFO` — plain-language explanations (steps, example, overview, strengths, limitations) displayed when clicking any model's info (`i`) button in the app.

---

### `ui_style.py`
Defines visual styling and client-side interactivity for `app.py`:
- `DIGIT_COLORS` (10 digit colors) and `PALETTES` (10 accent themes).
- `THEME`: Custom Gradio `Soft` theme using the Nunito font.
- `CSS`: Responsive layout, dark/light mode CSS variables, cards, tables, bars, and modals.
- `JS`: Browser-side script handling palette switching, dark/light mode persistence (`localStorage`), and opening/closing the About and Algorithm info modals.

---

### `requirements.txt` & `README.md`
- `requirements.txt`: Lists the 10 Python dependencies (`gradio`, `scikit-learn`, `imbalanced-learn`, `numpy`, `pandas`, `scipy`, `joblib`, `matplotlib`, `pillow`, `reportlab`).
- `README.md`: Quick-start commands (`--quick`, `--retrain`, `MNIST_LOCAL_DIR`) and file overview.
