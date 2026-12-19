"""Every setting of the project in one place. Change a value and the models are retrained."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "mnist"

# Printed on the first page of the documentation, e.g. ["Name 1 - ID", "Name 2 - ID"]
TEAM_MEMBERS = [
    "Nader Sherif - 20231538",
    "Ahmed Badr - 20235622",
    "Hamza Sayed - 20232888",
]

SEED = 42
N_FOLDS = 5

# Phase 1: Hyperparameter experiments (mean accuracy over the folds picks the value)
KNN_K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21]
TREE_DEPTHS = [2, 4, 6, 8, 10, 12, 15, 20, 25, None]
FOREST_DEPTHS = [5, 10, 15, 20, 25, 30, None]

# Phase 1: Fixed model settings
PCA_COMPONENTS = 50          # used by KNN and SVM
FOREST_TREES = 150
LOGREG_MAX_ITER = 300

# The extra models (SVM, neural net, clustering) train on a subset so that the first run stays short
N_EXTRA = int(os.environ.get("N_TRAIN", 20000))

# A largest/smallest class ratio above this would make balancing worthwhile
IMBALANCE_LIMIT = 1.5

QUICK_ROWS = 6000            # training images used by --quick (a test run, not for real results)

# Phase 2: Unsupervised Clustering settings (strictly features only — target/class column excluded)
PHASE2_N_SAMPLES = int(os.environ.get("PHASE2_N_SAMPLES", 5000))
PHASE2_PCA_COMPONENTS = 30
KMEANS_K_VALUES = list(range(2, 16))
AGGLOM_LINKAGES = ["ward", "complete", "average", "single"]
AGGLOM_K_VALUES = [2, 4, 6, 8, 10, 12, 15]
NEAREST_NEIGHBORS_K = 5

# Bonus Part 1: Exported .joblib paths (loaded directly by Streamlit without retraining)
ARTIFACTS_DIR = ROOT / "artifacts"
PHASE2_STUDY_PATH = ARTIFACTS_DIR / "phase2_study.json"
PHASE2_CHARTS_DIR = ARTIFACTS_DIR / "charts_phase2"
BEST_CLASSIFIER_PATH = ARTIFACTS_DIR / "best_classifier.joblib"
BEST_CLUSTERING_PATH = ARTIFACTS_DIR / "best_clustering.joblib"


def paths(quick=False):
    """Output folder, results file, model file and documentation file."""
    folder = ROOT / ("artifacts_quick" if quick else "artifacts")
    pdf = folder / "documentation_QUICK.pdf" if quick else ROOT / "documentation.pdf"
    return folder, folder / "study.json", folder / "models.joblib", pdf
