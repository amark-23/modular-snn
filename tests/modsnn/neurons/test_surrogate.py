import pytest
import torch

from modsnn.neurons import FastSigmoid


def test_forward_is_a_hard_threshold():
    distance = torch.tensor([-0.5, 0.0, 0.5])

    assert FastSigmoid()(distance).tolist() == [0.0, 1.0, 1.0]


def test_gradient_peaks_at_threshold():
    distance = torch.tensor([-0.1, 0.0, 0.1], requires_grad=True)

    FastSigmoid(slope=10.0)(distance).sum().backward()

    assert distance.grad.tolist() == pytest.approx([0.25, 1.0, 0.25])
