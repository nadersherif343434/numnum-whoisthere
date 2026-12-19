"""Phase 1 Extra Classifier: Multi-Layer Perceptron (Neural Network)."""
from sklearn.neural_network import MLPClassifier

from config import SEED

ALGORITHM_NAME = "Neural Net (MLP)"
ALGORITHM_PHASE = "Phase 1 (Extra Supervised)"


def build_model(hidden_layer_sizes=(128,), max_iter=30, random_state=SEED):
    """Single-hidden-layer MLP neural network on pixel features."""
    return MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        max_iter=max_iter,
        random_state=random_state,
    )
