# Neural Network From Scratch

We will build a neural network gradually using Python and NumPy.

## Learning sequence

1. One neuron and the weighted sum
2. Activation functions
3. Forward propagation
4. Loss functions
5. Gradient descent
6. Backpropagation

## Progress

### Completed

- Implemented a single neuron using a weighted sum and bias.
- Implemented ReLU activation.
- Implemented a reusable `Layer` that processes multiple neurons with Python loops.
- Verified the two-neuron layer output: `[2.5, 3.0]`.
- Reimplemented the layer with vectorized NumPy operations.
- Verified that the vectorized output matches the loop output.
- Implemented and compared ReLU, sigmoid, and tanh activation functions.
- Implemented mean squared error.
- Implemented binary cross-entropy for binary probabilities.

### Current milestone

Phase 1, Chapter 5 is complete. Next: learn gradient descent and parameter updates.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Run the first exercise:

```bash
python exercises/01_one_neuron.py
```

Run the reusable-layer exercise:

```bash
python exercises/02_layer.py
```

