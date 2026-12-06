"""Neural network that balances the classes for scikit-learn versions before 1.7.

It lives in its own file (not in train.py) so that a saved model that uses it can be loaded
again by predict.py: pickle records where a class was defined.
"""
import numpy as np
from sklearn.neural_network import MLPClassifier


class OversampledMLP(MLPClassifier):
    """MLPClassifier that balances the classes by repeating injury crashes during fit.
    Used only on scikit-learn versions where MLPClassifier.fit has no sample_weight."""

    def fit(self, X, y):
        y = np.asarray(y)
        rng = np.random.RandomState(self.random_state)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        extra = rng.choice(pos, max(len(neg) - len(pos), 0), replace=True)
        idx = np.concatenate([neg, pos, extra])
        rng.shuffle(idx)
        return super().fit(X[idx], y[idx])
