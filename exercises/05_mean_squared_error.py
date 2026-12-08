"""Exercise 5: calculate mean squared error."""

import numpy as np


predictions = np.array([0.95, 0.1, 0.05])
targets = np.array([1.0, 0.0, 0.0])


# TODO: calculate the error for each prediction.
# Hint: predictions - targets
errors = np.subtract(predictions, targets)

# TODO: square each error.
# Hint: errors ** 2
squared_errors = errors ** 2

# TODO: calculate the average squared error.
# Hint: np.mean(squared_errors)
loss = np.mean(squared_errors)

print("Errors =", errors)
print("Squared errors =", squared_errors)
print("Mean squared error =", loss)

