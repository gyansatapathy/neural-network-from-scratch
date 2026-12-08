# Loss Functions — Study Notes

## 1. What is a Loss Function?

A loss function measures how wrong a model's prediction is compared with the actual answer.

The training objective is to minimise this loss by adjusting the neural network's weights and biases.

### Loss vs Optimiser

| Component | Responsibility |
|---|---|
| Loss function | Measures prediction error |
| Optimiser | Adjusts weights and biases to reduce loss |
| Gradient descent | An optimisation algorithm used to update parameters |

---

## 2. Mean Squared Error (MSE)

**Commonly used for regression problems.**

MSE measures the average of squared differences between actual and predicted values.

### Formula

MSE = (1/n) × Σ(yᵢ - ŷᵢ)²

Where:
- n = number of predictions
- yᵢ = actual value
- ŷᵢ = predicted value
- (yᵢ - ŷᵢ)² = squared prediction error

### Example

Actual values: [100, 200]
Predicted values: [90, 180]

| House | Actual | Predicted | Squared error |
|---|---:|---:|---:|
| 1 | 100 | 90 | 100 |
| 2 | 200 | 180 | 400 |

MSE = (100 + 400) / 2 = **250**

### Why square the errors?

1. Avoids cancellation: positive and negative errors cannot cancel each other.
2. Penalises large errors: an error of 10 becomes 100; an error of 20 becomes 400.
3. Useful mathematically: squared error is differentiable, making it suitable for gradient-based optimisation.

### Why divide by n?

To calculate average squared error rather than total error. This makes the result less dependent on the number of predictions.

### When to use MSE?

- House-price prediction
- Temperature forecasting
- Sales forecasting
- Predicting numerical values

**Remember:** MSE measures average squared prediction error. Lower is generally better.

---

## 3. Binary Cross-Entropy (BCE)

**Commonly used for binary classification problems.**

BCE measures how well a model predicts probabilities for two classes.

Examples:
- Fraudulent vs legitimate transaction
- Spam vs not spam
- Customer churn vs no churn
- Disease detected vs not detected

### Formula

L = -[y log(p) + (1-y) log(1-p)]

Where:
- y = actual label (0 or 1)
- p = predicted probability of class 1
- log = natural logarithm

### Case 1: Actual label is 1

The formula simplifies to:

L = -log(p)

| Predicted probability | BCE loss (approx.) |
|---:|---:|
| 0.95 | 0.051 |
| 0.80 | 0.223 |
| 0.50 | 0.693 |
| 0.20 | 1.609 |
| 0.05 | 2.996 |

When the actual label is 1, predicting a probability closer to 1 gives a lower loss.

### Case 2: Actual label is 0

The formula simplifies to:

L = -log(1-p)

| Predicted probability | BCE loss (approx.) |
|---:|---:|
| 0.05 | 0.051 |
| 0.20 | 0.223 |
| 0.50 | 0.693 |
| 0.80 | 1.609 |
| 0.95 | 2.996 |

When the actual label is 0, predicting a probability closer to 0 gives a lower loss.

### Important intuition

BCE heavily penalises confident incorrect predictions.

For example:
- Actual fraud, predicted probability 0.95 → low loss.
- Actual fraud, predicted probability 0.05 → high loss.

The model is penalised when it is confident but wrong.

### When to use BCE?

- Fraud detection
- Spam detection
- Binary medical classification
- Customer churn prediction

**Remember:** BCE measures how well predicted probabilities match actual binary labels. Lower is better.

---

## 4. MSE vs BCE

| Feature | MSE | BCE |
|---|---|---|
| Full name | Mean Squared Error | Binary Cross-Entropy |
| Typical use | Regression | Binary classification |
| Prediction | Numerical value | Probability |
| Actual output | Continuous value | 0 or 1 |
| Measures | Squared prediction error | Probability prediction error |
| Example | House price | Fraud detection |

---

## 5. Probability Clipping in BCE

BCE uses logarithms:

-log(p)

But log(0) is undefined and tends towards negative infinity.

This can cause numerical problems when a model predicts exactly 0 or 1.

In practical implementations, probabilities are clipped to a small safe range:

```python
epsilon = 1e-7
p = np.clip(p, epsilon, 1 - epsilon)
```

This prevents logarithms of zero.

---

## 6. Key Takeaways

- Loss functions measure how wrong predictions are.
- MSE is commonly used for continuous numerical predictions.
- BCE is commonly used for binary classification.
- MSE squares errors, penalising larger errors more heavily.
- BCE penalises incorrect probability predictions, especially confident mistakes.
- The optimiser uses loss and gradients to update model weights.
- Training generally aims to minimise loss.

---

## 7. Learning Progress

**Completed conceptually:**
- Understanding loss functions
- Mean Squared Error
- Binary Cross-Entropy
- MSE vs BCE
- Probability clipping

**Pending practical implementation:**
- Implement MSE using NumPy
- Implement BCE using NumPy
- Test correct and incorrect predictions
- Understand the implementation before moving to derivatives and the chain rule
