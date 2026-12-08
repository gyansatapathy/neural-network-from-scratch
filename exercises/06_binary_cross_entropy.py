"""Exercise 6: calculate binary cross-entropy."""

import numpy as np


predictions = np.array([0.9, 0.2, 0.8])
targets = np.array([1.0, 0.0, 1.0])


example_losses = -(targets * np.log(predictions) + (1 - targets) * np.log(1 - predictions))

loss = np.mean(example_losses)

print("Example losses =", example_losses)
print("Binary cross-entropy =", loss)

