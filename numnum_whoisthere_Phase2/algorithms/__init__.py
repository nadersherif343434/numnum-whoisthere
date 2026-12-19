"""Per-algorithm modules for NumNum Phase 1 (Supervised) and Phase 2 (Unsupervised Clustering)."""
from . import (
    agglomerative,
    decision_tree,
    gmm,
    kmeans,
    knn,
    logistic_regression,
    mlp,
    naive_bayes,
    random_forest,
    svm,
)

ALL_ALGORITHMS = {
    "Logistic Regression": logistic_regression,
    "KNN": knn,
    "Naive Bayes": naive_bayes,
    "Decision Tree": decision_tree,
    "Random Forest": random_forest,
    "SVM (RBF)": svm,
    "Neural Net (MLP)": mlp,
    "Gaussian Mixture": gmm,
    "K-Means Clustering": kmeans,
    "Agglomerative Clustering": agglomerative,
}
