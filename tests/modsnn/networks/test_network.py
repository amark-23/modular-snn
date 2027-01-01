import pytest
import torch

from modsnn.core import simulate
from modsnn.modules import FeedforwardModule
from modsnn.networks import Connection, Network
from modsnn.neurons import LIFNeuron


def relay_chain(gate: float = 1.0) -> Network:
    """Two neurons in a row. Each one spikes as soon as it receives a spike."""
    return Network(
        components={"first": LIFNeuron(size=1), "second": LIFNeuron(size=1)},
        connections=[Connection("first", "second", gate=gate)],
        input_to="first",
        output_from="second",
    )


def single_pulse(steps: int = 5) -> torch.Tensor:
    inputs = torch.zeros(steps, 1, 1)
    inputs[0] = 1.0
    return inputs


def test_spikes_cross_a_connection_in_one_step():
    assert simulate(relay_chain(), single_pulse()).spikes.flatten().tolist() == [0, 1, 0, 0, 0]


def test_closed_gate_blocks_spikes():
    assert simulate(relay_chain(gate=0.0), single_pulse()).spikes.sum() == 0


def test_loops_are_allowed():
    network = Network(
        components={"a": LIFNeuron(size=1), "b": LIFNeuron(size=1)},
        connections=[Connection("a", "b"), Connection("b", "a")],
        input_to="a",
        output_from="b",
    )

    assert simulate(network, single_pulse(6)).spikes.flatten().tolist() == [0, 1, 0, 1, 0, 1]


def test_networks_can_be_nested():
    outer = Network(
        components={"inner": relay_chain(), "last": LIFNeuron(size=1)},
        connections=[Connection("inner", "last")],
        input_to="inner",
        output_from="last",
    )

    assert simulate(outer, single_pulse()).spikes.flatten().tolist() == [0, 0, 1, 0, 0]


def test_gradients_cross_modules():
    first = FeedforwardModule(in_size=4, neuron=LIFNeuron(size=3))
    second = FeedforwardModule(in_size=3, neuron=LIFNeuron(size=2))
    network = Network(
        {"first": first, "second": second}, [Connection("first", "second")], "first", "second"
    )

    simulate(network, torch.ones(20, 2, 4)).spikes.sum().backward()

    assert first.synapses.weight.grad is not None


def test_rejects_mismatched_channels():
    with pytest.raises(ValueError, match="sends 2 channels"):
        Network({"a": LIFNeuron(size=2), "b": LIFNeuron(size=3)}, [Connection("a", "b")], "a", "b")


def test_rejects_unknown_components():
    with pytest.raises(ValueError, match="unknown"):
        Network({"a": LIFNeuron(size=1)}, [Connection("a", "typo")], "a", "a")
