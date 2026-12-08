# Neural Network Activation Functions — Quick Reference

Activation functions transform a neuron's weighted sum into an output that the next layer can use.

The three activation functions we've studied are ReLU, Sigmoid and Tanh.

## 1. ReLU (Rectified Linear Unit)

**Formula:**

\[
ReLU(x)=\max(0,x)
\]

**Output range:** 0 to +∞

**How it works:**
- Negative input → returns 0.
- Positive input → returns the input unchanged.
- Zero input → returns 0.

**Real-world application: Image Recognition**

Imagine an AI identifying objects in photographs.

A neural network learns patterns such as:
- Edges and corners.
- Curves and shapes.
- Eyes, noses and other features.
- Complete objects and faces.

ReLU is commonly used in the hidden layers to help the network learn these patterns.

**Other applications:**
- Object detection.
- Image classification.
- Speech recognition.
- Deep learning hidden layers.

**Remember:** ReLU allows positive signals to pass through and blocks negative signals.

---

## 2. Sigmoid

**Formula:**

\[
\sigma(x)=\frac{1}{1+e^{-x}}
\]

**Output range:** 0 to 1

**How it works:**
- Very negative input → output approaches 0.
- Zero input → output is 0.5.
- Very positive input → output approaches 1.

**Real-world application: Fraud Detection**

Imagine a bank's AI model analysing a transaction.

It considers:
- Transaction amount.
- Transaction location.
- Merchant history.
- Unusual transaction patterns.

The model produces a raw numerical score. Sigmoid transforms it into a probability-like score.

Example:
- 0.95 → high fraud score.
- 0.80 → likely fraudulent.
- 0.10 → unlikely fraudulent.

A bank can use a threshold to decide whether to flag a transaction for review.

**Other applications:**
- Email spam detection.
- Customer churn prediction.
- Binary classification.
- Predicting whether a transaction is fraudulent.

**Remember:** Sigmoid is useful when the output represents one of two possible classes.

---

## 3. Tanh (Hyperbolic Tangent)

**Formula:**

\[
\tanh(x)=\frac{e^x-e^{-x}}{e^x+e^{-x}}
\]

**Output range:** -1 to +1

**How it works:**
- Negative input → negative output.
- Zero input → zero output.
- Positive input → positive output.

**Real-world application: Sequence Processing with RNNs and LSTMs**

Imagine an AI processing a sentence one word at a time.

A recurrent neural network needs to maintain an internal representation of information from earlier words.

Tanh is often used to transform these internal signals into a bounded range between -1 and +1.

This allows the network to represent positive and negative activations around zero.

**Other applications:**
- Recurrent Neural Networks (RNNs).
- LSTM networks.
- Some time-series prediction architectures.
- Neural networks that benefit from zero-centred activations.

**Remember:** Tanh is useful when a network needs bounded positive and negative signals.

---

## 4. Quick Comparison

| Property | ReLU | Sigmoid | Tanh |
|---|---|---|---|
| Output range | 0 to +∞ | 0 to 1 | -1 to +1 |
| Output at 0 | 0 | 0.5 | 0 |
| Negative input | 0 | Positive value | Negative value |
| Common usage | Hidden layers | Binary output | RNN/LSTM internal activations |
| Main purpose | Learn useful patterns | Probability-like score | Centred internal signals |

## 5. Numerical Example

For the same input values:

| Input | ReLU | Sigmoid | Tanh |
|---:|---:|---:|---:|
| -2 | 0.000 | 0.119 | -0.964 |
| 0 | 0.000 | 0.500 | 0.000 |
| 2 | 2.000 | 0.881 | 0.964 |

## 6. The easiest way to remember

- **ReLU:** Image recognition and hidden layers — passes positive signals.
- **Sigmoid:** Fraud detection — produces a score between 0 and 1.
- **Tanh:** RNNs and LSTMs — produces centred positive and negative signals.

### Important Note

Activation functions don't independently solve these problems. They are mathematical components inside a neural network, which must be trained on relevant data.

The choice of activation function depends on the architecture and the task.