"""Phase 1 Classifier: Naive Bayes (Gaussian, Multinomial, Bernoulli, PCA + Gaussian)."""
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.pipeline import Pipeline

from config import PCA_COMPONENTS, SEED

ALGORITHM_NAME = "Naive Bayes"
ALGORITHM_PHASE = "Phase 1 (Supervised)"
VARIANTS = ("Gaussian NB", "Multinomial NB", "Bernoulli NB", "PCA + Gaussian NB")


def build_model(variant="PCA + Gaussian NB", n_components=PCA_COMPONENTS, random_state=SEED):
    """Build one of the four Naive Bayes variants inside a clean pipeline."""
    if variant == "Gaussian NB":
        return Pipeline([("constant", VarianceThreshold()), ("model", GaussianNB())])
    if variant == "Multinomial NB":
        return Pipeline([("constant", VarianceThreshold()), ("model", MultinomialNB())])
    if variant == "Bernoulli NB":
        return Pipeline([("constant", VarianceThreshold()), ("model", BernoulliNB(binarize=0.5))])
    return Pipeline([
        ("constant", VarianceThreshold()),
        ("pca", PCA(n_components, random_state=random_state)),
        ("model", GaussianNB()),
    ])
