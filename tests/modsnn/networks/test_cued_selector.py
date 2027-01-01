import pytest
import torch

from modsnn.core import simulate
from modsnn.modules import FeedforwardModule, RecurrentModule
from modsnn.networks import CuedSelector, MatchUnit
from modsnn.neurons import LIFNeuron


def relay(in_size: int) -> FeedforwardModule:
    """One neuron that spikes on any input spike."""
    module = FeedforwardModule(in_size, LIFNeuron(size=1, time_constant=5.0))
    with torch.no_grad():
        module.synapses.weight.fill_(1.0)
        module.synapses.bias.zero_()
    return module


def latch(in_size: int) -> RecurrentModule:
    """One neuron that starts spiking on any input spike and never stops."""
    module = RecurrentModule(in_size, LIFNeuron(size=1, time_constant=5.0))
    with torch.no_grad():
        module.synapses.weight.fill_(1.0)
        module.synapses.bias.zero_()
        module.loop.weight.fill_(1.0)
    return module


def selector(comparator_weight: float) -> CuedSelector:
    """Channels are the value of the cue, its signal, and the signal of the turn-taker."""
    comparator = relay(3)
    with torch.no_grad():
        comparator.synapses.weight.fill_(comparator_weight)
    unit = MatchUnit(latch(2), comparator, channels=1, signal_channels=1, routed=False)
    return CuedSelector(unit, relay(1), change_wires=1)


def spikes_from(spike_times: dict[int, int], comparator_weight: float) -> list[int]:
    """Steps at which the turn-taker spikes, given the step of each input channel's spike."""
    inputs = torch.zeros(12, 1, 3)
    for channel, step in spike_times.items():
        inputs[step, 0, channel] = 1.0
    spikes = simulate(selector(comparator_weight), inputs).spikes
    return spikes.flatten().nonzero().flatten().tolist()


def test_signal_is_blocked_without_the_rule():
    assert spikes_from({2: 6}, comparator_weight=0.0) == []


def test_signal_passes_while_the_rule_is_held():
    assert spikes_from({0: 2, 2: 6}, comparator_weight=0.0) == [6]


def test_change_of_rule_reaches_the_turn_taker_one_step_later():
    assert spikes_from({0: 2}, comparator_weight=1.0)[0] == 3


def test_rejects_more_change_wires_than_the_turn_taker_has():
    unit = MatchUnit(latch(2), relay(3), channels=1, signal_channels=1, routed=False)
    with pytest.raises(ValueError):
        CuedSelector(unit, relay(1), change_wires=2)
