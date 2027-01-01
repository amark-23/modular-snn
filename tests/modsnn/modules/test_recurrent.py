import torch

from modsnn.core import simulate
from modsnn.modules import RecurrentModule
from modsnn.neurons import LIFNeuron


def self_exciting_neuron() -> RecurrentModule:
    """One neuron that spikes on any input spike, and again on its own spike."""
    module = RecurrentModule(in_size=1, neuron=LIFNeuron(size=1, time_constant=5.0))
    with torch.no_grad():
        module.synapses.weight.fill_(1.0)
        module.synapses.bias.zero_()
        module.loop.weight.fill_(1.0)
    return module


def single_pulse() -> torch.Tensor:
    inputs = torch.zeros(100, 1, 1)
    inputs[10] = 1.0
    return inputs


def test_loop_sustains_activity_after_the_input_ends():
    spikes = simulate(self_exciting_neuron(), single_pulse()).spikes.flatten()

    assert spikes[:10].sum() == 0
    assert spikes[10:].sum() == 90


def test_activity_stops_once_the_loop_is_cut():
    module = self_exciting_neuron()
    module.cut_loop()

    assert simulate(module, single_pulse()).spikes.sum() == 1


def test_gradients_reach_the_loop():
    module = RecurrentModule(in_size=4, neuron=LIFNeuron(size=3))

    simulate(module, torch.ones(20, 2, 4)).spikes.sum().backward()

    assert module.loop.weight.grad.abs().sum() > 0
