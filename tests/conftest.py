import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_two_class_trials(n_per_class=30, n_channels=6, n_times=320, seed=0):
    """Synthetic 'motor imagery' trials: each class has extra power on a different channel.

    This is the pattern CSP and tangent-space models are built to find
    (one hemisphere desynchronises more than the other), so a working
    model should separate the classes easily.
    """
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label in (0, 1):
        for _ in range(n_per_class):
            x = rng.standard_normal((n_channels, n_times))
            x[label] *= 3.0  # class 0 -> channel 0 louder, class 1 -> channel 1 louder
            X.append(x)
            y.append(label)
    X, y = np.array(X), np.array(y)
    order = rng.permutation(len(y))
    return X[order], y[order]


@pytest.fixture
def two_class_trials():
    return make_two_class_trials()


@pytest.fixture
def root():
    return ROOT
