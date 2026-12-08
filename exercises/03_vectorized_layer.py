"""Exercise 3: calculate the same layer output without a neuron loop."""

import numpy as np


inputs = np.array([2.0, 3.0, 1.0])

# One row per neuron, one column per input feature.
weights = np.array([
    [1.0, -1.0, 2.0],
    [1.0, 0.5, -1.0],
])

biases = np.array([-2.0, 0.5])


z = np.dot(weights, inputs) + biases

layer_output = np.maximum(0.0, z)

print("Pre-activation values =", z)
print("Layer output =", layer_output)

