"""Exercise 3: implement gradient-descent parameter updates.

In this exercise, gradients are GIVEN to you.
Do not calculate gradients or use derivatives yet — that is Chapter 7.
"""

import numpy as np


def update_parameter(parameter: np.ndarray, gradient: np.ndarray, learning_rate: float) -> np.ndarray:
    """Return the parameter after one gradient-descent update.

    TODO:
    1. Calculate the adjustment using the learning rate and gradient.
    2. Subtract that adjustment from the current parameter.
    3. Return the updated parameter without modifying the input in place.

    The same function should work for both weights and biases.
    """
    raise NotImplementedError("Implement the gradient-descent update")


# -------------------------
# Exercise A: update weights
# -------------------------

weights = np.array([10.0, 5.0])
weight_gradients = np.array([2.0, -4.0])
learning_rate = 0.1

# TODO: call update_parameter(...) and print the updated weights.
# Expected result: [9.8, 5.4]


# -------------------------
# Exercise B: update biases
# -------------------------

biases = np.array([1.0, -2.0])
bias_gradients = np.array([0.5, -1.5])
learning_rate = 0.2

# TODO: call update_parameter(...) and print the updated biases.
# Expected result: [0.9, -1.7]


# -------------------------
# Exercise C: verify your function
# -------------------------

# Uncomment these checks after implementing the function.
#
# updated_weights = update_parameter(weights, weight_gradients, 0.1)
# updated_biases = update_parameter(biases, bias_gradients, 0.2)
#
# np.testing.assert_allclose(updated_weights, np.array([9.8, 5.4]))
# np.testing.assert_allclose(updated_biases, np.array([0.9, -1.7]))
#
# # Confirm the original parameters were not modified.
# np.testing.assert_allclose(weights, np.array([10.0, 5.0]))
# np.testing.assert_allclose(biases, np.array([1.0, -2.0]))
#
# print("All checks passed!")
