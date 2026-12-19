"""Every model of the app.

CORE  : the five classifiers that are tuned, evaluated and compared.
EXTRA : SVM, a small neural network and three clustering models that also vote in the app.

Anything that learns from data (constant-pixel removal, PCA) is a pipeline step, so
cross-validation refits it on the training part of every fold.
"""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import FOREST_TREES, LOGREG_MAX_ITER, PCA_COMPONENTS, SEED

CORE = ("Logistic Regression", "KNN", "Naive Bayes", "Decision Tree", "Random Forest")
UNSUPERVISED = ("K-Means", "Gaussian Mixture", "Agglomerative (Ward)")
NB_VARIANTS = ("Gaussian NB", "Multinomial NB", "Bernoulli NB", "PCA + Gaussian NB")


def _pipeline(*steps):
    """Constant pixels carry no information: drop them first (learned on training data only)."""
    return Pipeline([("constant", VarianceThreshold())] + list(steps))


def logistic_regression():
    return _pipeline(("model", LogisticRegression(max_iter=LOGREG_MAX_ITER)))


def knn(k):
    return _pipeline(
        ("pca", PCA(PCA_COMPONENTS, random_state=SEED)),
        ("model", KNeighborsClassifier(k, weights="distance")),
    )


def naive_bayes(variant):
    if variant == "Gaussian NB":
        return _pipeline(("model", GaussianNB()))
    if variant == "Multinomial NB":
        return _pipeline(("model", MultinomialNB()))
    if variant == "Bernoulli NB":
        return _pipeline(("model", BernoulliNB(binarize=0.5)))
    return _pipeline(("pca", PCA(PCA_COMPONENTS, random_state=SEED)), ("model", GaussianNB()))


def decision_tree(max_depth):
    return _pipeline(("model", DecisionTreeClassifier(max_depth=max_depth, random_state=SEED)))


def random_forest(max_depth, n_jobs=-1):
    forest = RandomForestClassifier(
        n_estimators=FOREST_TREES, max_depth=max_depth, n_jobs=n_jobs, random_state=SEED
    )
    return _pipeline(("model", forest))


class ClusterClassifier:
    """An unsupervised clustering model used as a digit classifier.

    Step 1: clusters are discovered from pixels alone. Labels are never used here.
    Step 2: each cluster is named after the digit that is most common inside it.
    A drawing is then assigned to clusters (softly) and inherits their names.
    """

    def __init__(self, kind, n_clusters, n_components=40):
        self.kind, self.k, self.n_components = kind, n_clusters, n_components

    def fit(self, X, y):
        self.pca = PCA(self.n_components, random_state=42).fit(X)
        Z = self.pca.transform(X)
        self.temp = None

        if self.kind == "kmeans":
            self.centers_ = KMeans(self.k, n_init=3, random_state=42).fit(Z).cluster_centers_
        elif self.kind == "gmm":
            self.gmm = GaussianMixture(
                self.k, covariance_type="diag", reg_covar=1e-3, random_state=42
            ).fit(Z)
            self.centers_ = self.gmm.means_
        else:
            sub = np.random.RandomState(42).permutation(len(Z))[:4000]
            lab = AgglomerativeClustering(self.k, linkage="ward").fit_predict(Z[sub])
            self.centers_ = np.array([Z[sub][lab == c].mean(axis=0) for c in range(self.k)])

        if self.kind != "gmm":
            self.temp = 0.1 * self._sqdist(Z).min(axis=1).mean()

        counts = np.full((self.k, 10), 0.5)
        np.add.at(counts, (self._responsibilities(Z).argmax(axis=1), y), 1)
        self.cluster_digit = counts.argmax(axis=1)
        self.cluster_probs = counts / counts.sum(axis=1, keepdims=True)
        return self

    def _sqdist(self, Z):
        C = self.centers_
        return np.maximum((Z**2).sum(1, keepdims=True) - 2 * Z @ C.T + (C**2).sum(1), 0)

    def _responsibilities(self, Z):
        if self.kind == "gmm":
            return self.gmm.predict_proba(Z)
        d2 = self._sqdist(Z)
        w = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / self.temp)
        return w / w.sum(axis=1, keepdims=True)

    def predict_proba(self, X):
        return self._responsibilities(self.pca.transform(X)) @ self.cluster_probs

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def prototype(self, X):
        """The closest cluster's average image, its id, and the digit it was named after."""
        r = self._responsibilities(self.pca.transform(X))[0]
        c = int(r.argmax())
        img = self.pca.inverse_transform(self.centers_[c : c + 1])[0].reshape(28, 28)
        img = img.clip(0, None)
        return img / max(img.max(), 1e-6), c, int(self.cluster_digit[c])


def extra_models():
    return {
        "SVM (RBF)": make_pipeline(
            PCA(PCA_COMPONENTS, random_state=SEED),
            CalibratedClassifierCV(SVC(C=5, gamma="scale"), ensemble=False, cv=3),
        ),
        "Neural Net (MLP)": MLPClassifier(hidden_layer_sizes=(128,), max_iter=30, random_state=SEED),
        "K-Means": ClusterClassifier("kmeans", 64),
        "Gaussian Mixture": ClusterClassifier("gmm", 32),
        "Agglomerative (Ward)": ClusterClassifier("ward", 40),
    }
