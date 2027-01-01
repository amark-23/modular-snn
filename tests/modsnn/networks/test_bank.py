import pytest
import torch

from modsnn.core import simulate
from modsnn.modules import RecurrentModule
from modsnn.networks import Bank
from modsnn.neurons import LIFNeuron


def latch(in_size: int = 1) -> RecurrentModule:
    """One neuron that starts spiking on any input spike and never stops."""
    module = RecurrentModule(in_size, LIFNeuron(size=1, time_constant=5.0))
    with torch.no_grad():
        module.synapses.weight.fill_(1.0)
        module.synapses.bias.zero_()
        module.loop.weight.fill_(1.0)
    return module


def test_copies_keep_separate_states():
    inputs = torch.zeros(20, 2, 3)
    inputs[5, 0, 1] = 1.0  # first trial, second copy
    inputs[5, 1, 2] = 1.0  # second trial, third copy

    spikes = simulate(Bank(latch(), copies=3), inputs).spikes

    assert spikes[-1].tolist() == [[0, 1, 0], [0, 0, 1]]


def test_shared_channels_reach_every_copy():
    inputs = torch.zeros(20, 1, 4)
    inputs[5, 0, 3] = 1.0

    spikes = simulate(Bank(latch(in_size=2), copies=3, shared_size=1), inputs).spikes

    assert spikes[-1].tolist() == [[1, 1, 1]]


def test_size_of_the_bank_does_not_add_parameters():
    def count(component):
        return sum(p.numel() for p in component.parameters())

    assert count(Bank(latch(), copies=32)) == count(latch())


@pytest.mark.parametrize("settings", [{"copies": 0}, {"copies": 2, "shared_size": 1}])
def test_rejects_invalid_sizes(settings):
    with pytest.raises(ValueError):
        Bank(latch(), **settings)
