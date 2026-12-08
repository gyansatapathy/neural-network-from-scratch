"""Exercise 2: use a reusable Layer with two neurons."""

import numpy as np

from neural_network.layer import Layer


inputs = np.array([2.0, 3.0, 1.0])

# Each row contains the weights for one neuron.
weights = np.array([
    [1.0, -1.0, 2.0],
    [1.0, 0.5, -1.0],
])

# Each bias belongs to the neuron in the same position.
biases = np.array([1.5, 0.5])

layer = Layer(weights, biases)

print(layer.forward(inputs))

