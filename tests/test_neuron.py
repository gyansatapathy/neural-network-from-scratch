import numpy as np

from neural_network.neuron import weighted_sum


def test_weighted_sum_matches_manual_calculation():
    inputs = np.array([2.0, 3.0, 1.0])
    weights = np.array([0.5, -1.0, 2.0])

    # 2*0.5 + 3*(-1) + 1*2 + 0.5 = 0.5
    assert weighted_sum(inputs, weights, 0.5) == 0.5

