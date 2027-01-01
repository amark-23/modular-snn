import torch

from modsnn.core import simulate
from modsnn.neurons import LIFNeuron


def test_recording_covers_every_step():
    recording = simulate(LIFNeuron(size=3), torch.zeros(7, 2, 3))

    assert recording.spikes.shape == (7, 2, 3)
    assert len(recording.states) == 7


def test_each_simulation_starts_from_rest():
    neuron = LIFNeuron(size=1)
    inputs = torch.full((50, 1, 1), 0.1)

    first, second = simulate(neuron, inputs), simulate(neuron, inputs)

    assert torch.equal(first.spikes, second.spikes)
