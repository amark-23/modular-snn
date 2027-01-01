import pytest
import torch

from modsnn.core import simulate
from modsnn.modules import FeedforwardModule
from modsnn.networks import MatchUnit
from modsnn.neurons import LIFNeuron


def relay(in_size: int) -> FeedforwardModule:
    """One neuron that spikes on any input spike."""
    module = FeedforwardModule(in_size, LIFNeuron(size=1, time_constant=5.0))
    with torch.no_grad():
        module.synapses.weight.fill_(1.0)
        module.synapses.bias.zero_()
    return module


def unit() -> MatchUnit:
    return MatchUnit(relay(2), relay(3), channels=1, signal_channels=1)


def first_spike(channel: int) -> int:
    inputs = torch.zeros(10, 1, 3)
    inputs[2, 0, channel] = 1.0
    return int(simulate(unit(), inputs).spikes.flatten().nonzero()[0])


def test_comparator_input_acts_at_once():
    assert first_spike(channel=1) == 2


def test_memory_input_reaches_the_comparator_one_step_later():
    assert first_spike(channel=0) == 3


def test_rejects_blocks_that_do_not_fit():
    with pytest.raises(ValueError, match="comparator"):
        MatchUnit(relay(2), relay(2), channels=1, signal_channels=1)
