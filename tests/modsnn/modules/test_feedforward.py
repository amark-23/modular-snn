import torch

from modsnn.core import simulate
from modsnn.modules import FeedforwardModule
from modsnn.neurons import LIFNeuron


def test_gradients_reach_synapses_through_spikes():
    module = FeedforwardModule(in_size=4, neuron=LIFNeuron(size=3))

    simulate(module, torch.ones(20, 2, 4)).spikes.sum().backward()

    assert module.synapses.weight.grad.abs().sum() > 0


def test_freeze_stops_training():
    module = FeedforwardModule(in_size=4, neuron=LIFNeuron(size=3)).freeze()

    assert not any(p.requires_grad for p in module.parameters())
