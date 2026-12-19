"""Phase 1 Extra Classifier: Support Vector Machine (RBF Kernel with Probability Calibration)."""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

from config import PCA_COMPONENTS, SEED

ALGORITHM_NAME = "SVM (RBF)"
ALGORITHM_PHASE = "Phase 1 (Extra Supervised)"


def build_model(c_value=5.0, n_components=PCA_COMPONENTS, random_state=SEED):
    """PCA followed by a calibrated RBF-kernel Support Vector Machine."""
    return make_pipeline(
        PCA(n_components, random_state=random_state),
        CalibratedClassifierCV(SVC(C=c_value, gamma="scale"), ensemble=False, cv=3),
    )
