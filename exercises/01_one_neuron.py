"""Exercise 1: calculate the output of one neuron."""

import numpy as np

from neural_network.neuron import activation, weighted_sum


# Three input features received by the neuron.
inputs = np.array([2.0, 3.0, 1.0])

# One weight corresponds to each input feature.
weights = np.array([1.0, -1.0, 2.0])

# The bias shifts the weighted sum.
bias = 1.5

weights_2 = np.array([1.0, 0.5, -1.0])
bias_2 = 0.5


z = weighted_sum(inputs, weights, bias)
print("Pre activation value =", z)

output_1 = activation(z)
print("Post activation value =", output_1)

z2 = weighted_sum(inputs, weights_2, bias_2)
print("Pre activation value =", z2)
output_2 = activation(z2)
print("Post activation value =", output_2)

layer_output = np.array([output_1, output_2])
print("Layer output =", layer_output)

