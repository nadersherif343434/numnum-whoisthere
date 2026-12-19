"""Model facade re-exporting all Phase 1 (Supervised) and Phase 2 (Unsupervised) algorithms.

Each algorithm lives in its own dedicated file under algorithms/:
- Phase 1 Core: logistic_regression.py, knn.py, naive_bayes.py, decision_tree.py, random_forest.py
- Phase 1 Extra: svm.py, mlp.py, gmm.py
- Phase 2 Unsupervised: kmeans.py, agglomerative.py
"""
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA

from algorithms import (
    agglomerative,
    decision_tree as dt_mod,
    gmm as gmm_mod,
    kmeans,
    knn as knn_mod,
    logistic_regression as lr_mod,
    mlp as mlp_mod,
    naive_bayes as nb_mod,
    random_forest as rf_mod,
    svm as svm_mod,
)

CORE = ("Logistic Regression", "KNN", "Naive Bayes", "Decision Tree", "Random Forest")
UNSUPERVISED = ("K-Means", "Gaussian Mixture", "Agglomerative (Ward)")
PHASE2_CLUSTERING = ("K-Means Clustering", "Agglomerative Clustering")
NB_VARIANTS = nb_mod.VARIANTS


def logistic_regression():
    return lr_mod.build_model()


def knn(k):
    return knn_mod.build_model(k)


def naive_bayes(variant):
    return nb_mod.build_model(variant)


def decision_tree(max_depth):
    return dt_mod.build_model(max_depth)


def random_forest(max_depth, n_jobs=-1):
    return rf_mod.build_model(max_depth, n_jobs=n_jobs)


class ClusterClassifier:
    """Phase 1 compatibility wrapper for unsupervised digit-prototype voting in the drawing app."""

    def __init__(self, kind, n_clusters, n_components=40):
        self.kind, self.k, self.n_components = kind, n_clusters, n_components

    def fit(self, X, y):
        self.pca = PCA(self.n_components, random_state=42).fit(X)
        Z = self.pca.transform(X)
        self.temp = None

        if self.kind == "kmeans":
            self.centers_ = KMeans(self.k, n_init=3, random_state=42).fit(Z).cluster_centers_
        elif self.kind == "gmm":
            self.gmm = gmm_mod.build_gmm(self.k, random_state=42).fit(Z)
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
        "SVM (RBF)": svm_mod.build_model(),
        "Neural Net (MLP)": mlp_mod.build_model(),
        "K-Means": ClusterClassifier("kmeans", 64),
        "Gaussian Mixture": ClusterClassifier("gmm", 32),
        "Agglomerative (Ward)": ClusterClassifier("ward", 40),
    }


__all__ = [
    "CORE",
    "UNSUPERVISED",
    "PHASE2_CLUSTERING",
    "NB_VARIANTS",
    "ClusterClassifier",
    "logistic_regression",
    "knn",
    "naive_bayes",
    "decision_tree",
    "random_forest",
    "extra_models",
    "kmeans",
    "agglomerative",
]
