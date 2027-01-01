import torch

from modsnn.central import GatedUnit
from modsnn.core import simulate
from modsnn.modules import FeedforwardModule, RecurrentModule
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


def outputs(gate: float) -> torch.Tensor:
    """(time, [comparator, memory]) for one input spike at step 3."""
    inputs = torch.zeros(10, 1, 2)
    inputs[3, 0, 0] = 1.0
    inputs[:, 0, 1] = gate
    return simulate(GatedUnit(latch(1), relay(2)), inputs).spikes[:, 0]


def test_open_gate_compares_and_stores():
    spikes = outputs(gate=1.0)

    assert spikes[3, 0] == 1
    assert spikes[3:, 1].all()


def test_closed_gate_compares_without_storing():
    spikes = outputs(gate=0.0)

    assert spikes[3, 0] == 1
    assert spikes[:, 1].sum() == 0
