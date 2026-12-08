"""A reusable neural-network layer."""

import numpy as np

from neural_network.neuron import activation, weighted_sum


class Layer:
    """A collection of neurons that share the same input vector."""

    def __init__(self, weights: np.ndarray, biases: np.ndarray) -> None:
        self.weights = weights
        self.biases = biases

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """Return this layer's activated outputs for one input vector."""
        outputs = []

        for neuron_weights, bias in zip(self.weights, self.biases):
            z = weighted_sum(inputs, neuron_weights, bias)
            output = activation(z)
            outputs.append(output)

        return np.array(outputs)

