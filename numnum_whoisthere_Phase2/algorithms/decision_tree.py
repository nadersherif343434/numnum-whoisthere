"""Phase 1 Classifier: Decision Tree (CART with Gini impurity)."""
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from config import SEED

ALGORITHM_NAME = "Decision Tree"
ALGORITHM_PHASE = "Phase 1 (Supervised)"


def build_model(max_depth=None, random_state=SEED):
    """Constant-pixel removal followed by a Decision Tree classifier."""
    return Pipeline([
        ("constant", VarianceThreshold()),
        ("model", DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)),
    ])
