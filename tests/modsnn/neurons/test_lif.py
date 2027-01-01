import math

import pytest
import torch

from modsnn.core import simulate
from modsnn.neurons import LIFNeuron


def constant(current: float, steps: int) -> torch.Tensor:
    return torch.full((steps, 1, 1), current)


def test_membrane_decays_exponentially_without_input():
    neuron = LIFNeuron(size=1, time_constant=10.0)
    state = torch.tensor([[0.8]])

    for _ in range(10):
        _, state = neuron(torch.zeros(1, 1), state)

    assert state.item() == pytest.approx(0.8 * math.exp(-1), rel=1e-5)


def test_never_spikes_below_minimum_current():
    neuron = LIFNeuron(size=1)
    recording = simulate(neuron, constant(0.95 * neuron.minimum_current, 2000))

    assert recording.spikes.sum() == 0
    assert recording.states[-1].item() == pytest.approx(0.95, rel=1e-3)


def test_first_spike_time_matches_closed_form():
    neuron = LIFNeuron(size=1, time_constant=20.0)
    current = 2.0 * neuron.minimum_current
    # From rest V(n) = V_inf * (1 - exp(-n / tau)) with V_inf = 2, so V reaches 1 at n = tau ln 2.
    expected_step = math.ceil(20.0 * math.log(2.0))

    spikes = simulate(neuron, constant(current, 50)).spikes.flatten()

    assert int(spikes.nonzero()[0]) + 1 == expected_step


def test_reset_subtracts_threshold():
    neuron = LIFNeuron(size=1, threshold=1.0)

    spikes, membrane = neuron(torch.tensor([[1.3]]), neuron.initial_state(1))

    assert spikes.item() == 1.0
    assert membrane.item() == pytest.approx(0.3, rel=1e-5)


@pytest.mark.parametrize("kwargs", [{"time_constant": 0}, {"threshold": -1}])
def test_rejects_non_positive_parameters(kwargs):
    with pytest.raises(ValueError):
        LIFNeuron(size=1, **kwargs)


def test_full_reset_leaves_no_remainder():
    """After one strong input, a partial reset keeps spiking and a full reset does not."""
    inputs = torch.zeros(10, 1, 1)
    inputs[0] = 5.0

    partial = simulate(LIFNeuron(size=1), inputs).spikes
    full = simulate(LIFNeuron(size=1, full_reset=True), inputs).spikes

    assert partial.sum() > 1
    assert full.flatten().tolist() == [1.0] + [0.0] * 9


def test_every_neuron_can_have_its_own_time_constant():
    neuron = LIFNeuron(size=2, time_constant=[5.0, 20.0])

    _, state = neuron(torch.zeros(1, 2), torch.tensor([[0.8, 0.8]]))

    assert state[0].tolist() == pytest.approx(
        [0.8 * math.exp(-1 / 5), 0.8 * math.exp(-1 / 20)], rel=1e-5
    )


def test_rejects_a_wrong_number_of_time_constants():
    with pytest.raises(ValueError):
        LIFNeuron(size=3, time_constant=[5.0, 20.0])
