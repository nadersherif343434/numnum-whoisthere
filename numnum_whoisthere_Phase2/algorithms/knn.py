"""Phase 1 Classifier: K-Nearest Neighbors (PCA + Distance-Weighted KNN)."""
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from config import PCA_COMPONENTS, SEED

ALGORITHM_NAME = "KNN"
ALGORITHM_PHASE = "Phase 1 (Supervised)"


def build_model(k=3, n_components=PCA_COMPONENTS, random_state=SEED):
    """Constant-pixel removal, PCA dimensionality reduction, and distance-weighted KNN."""
    return Pipeline([
        ("constant", VarianceThreshold()),
        ("pca", PCA(n_components, random_state=random_state)),
        ("model", KNeighborsClassifier(k, weights="distance")),
    ])
