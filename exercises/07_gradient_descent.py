"""Exercise 3: implement gradient-descent parameter updates.

In this exercise, gradients are GIVEN to you.
Do not calculate gradients or use derivatives yet — that is Chapter 7.
"""

import numpy as np


def update_parameter(parameter: np.ndarray, gradient: np.ndarray, learning_rate: float) -> np.ndarray:
    return parameter - learning_rate * gradient


# -------------------------
# Exercise A: update weights
# -------------------------

weights = np.array([10.0, 5.0])
weight_gradients = np.array([2.0, -4.0])
learning_rate = 0.1

print(update_parameter(weights, weight_gradients, learning_rate))


# -------------------------
# Exercise B: update biases
# -------------------------

biases = np.array([1.0, -2.0])
bias_gradients = np.array([0.5, -1.5])
learning_rate = 0.2

print(update_parameter(biases, bias_gradients, learning_rate))


# -------------------------
# Exercise C: verify your function
# -------------------------

# Uncomment these checks after implementing the function.

updated_weights = update_parameter(weights, weight_gradients, 0.1)
updated_biases = update_parameter(biases, bias_gradients, 0.2)

np.testing.assert_allclose(updated_weights, np.array([9.8, 5.4]))
np.testing.assert_allclose(updated_biases, np.array([0.9, -1.7]))

# Confirm the original parameters were not modified.
np.testing.assert_allclose(weights, np.array([10.0, 5.0]))
np.testing.assert_allclose(biases, np.array([1.0, -2.0]))

print("All checks passed!")
