"""Phase 1 Classifier: Random Forest ensemble."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline

from config import FOREST_TREES, SEED

ALGORITHM_NAME = "Random Forest"
ALGORITHM_PHASE = "Phase 1 (Supervised)"


def build_model(max_depth=None, n_estimators=FOREST_TREES, n_jobs=-1, random_state=SEED):
    """Constant-pixel removal followed by a Random Forest classifier."""
    forest = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        n_jobs=n_jobs,
        random_state=random_state,
    )
    return Pipeline([("constant", VarianceThreshold()), ("model", forest)])
