"""Phase 1 Extra Unsupervised Model: Gaussian Mixture Model (GMM)."""
from sklearn.mixture import GaussianMixture

from config import SEED

ALGORITHM_NAME = "Gaussian Mixture"
ALGORITHM_PHASE = "Phase 1 (Extra Unsupervised)"


def build_gmm(n_components=32, random_state=SEED):
    """Diagonal-covariance Gaussian Mixture model."""
    return GaussianMixture(
        n_components=n_components,
        covariance_type="diag",
        reg_covar=1e-3,
        random_state=random_state,
    )
