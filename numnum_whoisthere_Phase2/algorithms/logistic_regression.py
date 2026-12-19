"""Phase 1 Classifier: Multinomial Logistic Regression."""
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config import LOGREG_MAX_ITER

ALGORITHM_NAME = "Logistic Regression"
ALGORITHM_PHASE = "Phase 1 (Supervised)"


def build_model(max_iter=LOGREG_MAX_ITER):
    """Constant-pixel removal followed by L2-regularised multinomial Logistic Regression."""
    return Pipeline([
        ("constant", VarianceThreshold()),
        ("model", LogisticRegression(max_iter=max_iter)),
    ])
