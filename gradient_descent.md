# Gradient Descent — Study Notes

## 1. What is Gradient Descent?

A neural network makes predictions using parameters such as weights and biases. A loss function measures how far those predictions are from the actual answers.

**Gradient descent is an optimisation method that updates the parameters to reduce the loss.**

The basic cycle is:

1. Calculate the current loss.
2. Use the gradients to determine how each parameter should change.
3. Update the parameters.
4. Calculate the loss again.
5. Repeat during training.

The goal is to move the parameters towards values that produce a lower loss.

---

## 2. The Parameter Update Formula

For a weight:

\[
w_{new} = w_{old} - (learning\ rate \times gradient)
\]

The same rule applies to a bias:

\[
b_{new} = b_{old} - (learning\ rate \times gradient)
\]

Where:

- **Old parameter:** the current weight or bias.
- **Gradient:** indicates how the loss changes when that parameter changes.
- **Learning rate:** controls the size of the update.
- **New parameter:** the value after the update.

Each parameter has its own gradient.

### Example

Suppose:

- Current weight = 5
- Gradient = 2
- Learning rate = 0.1

\[
w_{new} = 5 - (0.1 \times 2) = 4.8
\]

The updated weight is **4.8**.

---

## 3. Understanding the Gradient's Direction

The sign of the gradient tells us which direction gradient descent moves the parameter.

| Gradient | Update behaviour | Reason |
|---:|---|---|
| Positive | Parameter decreases | Subtracting a positive update |
| Negative | Parameter increases | Subtracting a negative update |
| Zero | No change | The update is zero |

### Example: Negative gradient

Suppose:

- Current weight = 5
- Gradient = -2
- Learning rate = 0.1

\[
w_{new} = 5 - (0.1 \times -2)
\]

\[
w_{new} = 5 + 0.2 = 5.2
\]

The weight increases because subtracting a negative number is equivalent to adding a positive number.

**Important intuition:** Gradient descent moves in the direction that locally reduces the loss. A negative gradient means increasing that parameter is the loss-reducing direction.

---

## 4. What is the Learning Rate?

The learning rate is a value chosen by the engineer. It controls how large each parameter update is.

### Learning rate too small

- Parameter updates are tiny.
- Training can take a long time.
- The model may make very slow progress.

### Learning rate too large

- Updates can overshoot a good parameter value.
- Loss may fluctuate or increase.
- Training can become unstable.

The learning rate is a hyperparameter. It is not calculated from the gradient.

The learning rate can also be changed during training. A new learning rate affects the next update; it does not reset the parameters to their earlier values.

---

## 5. Weights and Biases Are Both Updated

Weights and biases are both trainable parameters.

They use the same update rule, but each has its own gradient:

\[
w_{new} = w_{old} - (learning\ rate \times gradient_w)
\]

\[
b_{new} = b_{old} - (learning\ rate \times gradient_b)
\]

A layer can therefore update all its weights and biases during training.

---

## 6. Updating Parameters with NumPy

NumPy supports element-wise operations on arrays. This lets us update multiple parameters without writing a Python loop.

### Example

```python
import numpy as np

weights = np.array([10.0, 5.0])
gradients = np.array([2.0, -4.0])
learning_rate = 0.1

updated_weights = weights - learning_rate * gradients

print(updated_weights)
# [9.8 5.4]
```

NumPy performs the operations element by element:

- First parameter: 10 - (0.1 × 2) = 9.8
- Second parameter: 5 - (0.1 × -4) = 5.4

The same operation works for biases.

### Reusable update function

```python
def update_parameter(parameter, gradient, learning_rate):
    return parameter - learning_rate * gradient
```

This function works with both weight arrays and bias arrays, provided their shapes are compatible.

It returns a new array and does not modify the original parameter array in place.

---

## 7. Important Distinction: Gradient vs Learning Rate

| Gradient | Learning rate |
|---|---|
| Indicates how loss changes with a parameter | Controls the size of the update |
| Calculated mathematically during training | Chosen by the engineer |
| Can be positive, negative, or zero | Usually a small positive value |
| Different for each parameter | Commonly shared across parameters in a training step |

**Note for this chapter:** Gradients are supplied in the exercise. How a neural network calculates them using derivatives is covered in the next chapter.

---

## 8. Key Takeaways

- Gradient descent updates model parameters to reduce loss.
- The update rule is: parameter minus learning rate multiplied by gradient.
- Positive gradients decrease parameters; negative gradients increase them.
- Zero gradient produces no update for that parameter.
- Learning rate controls update size.
- Both weights and biases use the same update rule.
- NumPy can update arrays element-wise without an explicit loop.
- Gradients are calculated by the model; their derivation is the next chapter's topic.

---

## 9. Learning Progress

**Covered:**
- Purpose and intuition of gradient descent
- Parameter update formula
- Positive, negative, and zero gradients
- Learning rate and its effect on training
- Updating weights and biases

**Implementation:**
- Implemented a reusable NumPy parameter-update function
- Verified weight updates
- Verified bias updates
- Verified that original parameter arrays remain unchanged

**Next chapter:**
- Derivatives and the chain rule — understanding how gradients are calculated.
