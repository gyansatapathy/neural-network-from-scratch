"""Exercise 4: compare ReLU, sigmoid, and tanh."""

import numpy as np


values = np.array([-2.0, 0.0, 2.0])


def relu(value: float) -> float:
    return max(0.0, value)


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + np.exp(-value))


def tanh(value: float) -> float:
    return np.tanh(value)


for value in values:
    print(
        "value =",
        value,
        "relu =",
        relu(value),
        "sigmoid =",
        sigmoid(value),
        "tanh =",
        tanh(value),
    )

