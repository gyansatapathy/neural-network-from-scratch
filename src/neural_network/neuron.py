"""The smallest useful neural-network building block: one neuron."""

import numpy as np


def weighted_sum(inputs: np.ndarray, weights: np.ndarray, bias: float) -> float:
    """Return z = inputs · weights + bias for one neuron."""
    return float(np.dot(inputs, weights) + bias)


def activation(z: float) -> float:
    """Return the output of one neuron after applying the ReLU activation function."""
    if z > 0:
        return z
    else:
        return 0.0

