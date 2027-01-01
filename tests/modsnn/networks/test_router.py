import pytest
import torch

from modsnn.core import simulate
from modsnn.modules import FeedforwardModule
from modsnn.networks import Router
from modsnn.neurons import LIFNeuron


def module(in_size: int, weight: float, biases: list[float]) -> FeedforwardModule:
    result = FeedforwardModule(in_size, LIFNeuron(size=len(biases), time_constant=5.0))
    with torch.no_grad():
        result.synapses.weight.fill_(weight)
        result.synapses.bias.copy_(torch.tensor(biases))
    return result


def test_only_the_selected_copy_receives_the_input():
    always_second = module(in_size=1, weight=0.0, biases=[0.0, 1.0])
    relay = module(in_size=2, weight=1.0, biases=[0.0])
    inputs = torch.zeros(10, 1, 2)
    inputs[4, 0, 0] = 1.0

    spikes = simulate(Router(always_second, relay), inputs).spikes[:, 0]

    assert spikes.sum(dim=0).tolist() == [0, 1]
    assert spikes[4].tolist() == [0, 1]


def test_rejects_a_selector_with_more_channels_than_the_block():
    with pytest.raises(ValueError):
        Router(module(3, 0.0, [0.0, 1.0]), module(2, 1.0, [0.0]))


def test_copies_do_not_receive_the_channels_of_the_selector():
    always_second = module(in_size=2, weight=0.0, biases=[0.0, 1.0])
    relay = module(in_size=2, weight=1.0, biases=[0.0])
    router = Router(always_second, relay, selector_only=1)
    inputs = torch.zeros(10, 1, 3)
    inputs[4, 0, 0] = 1.0  # selector only
    inputs[7, 0, 1] = 1.0  # block only

    spikes = simulate(router, inputs).spikes[:, 0]

    assert router.in_size == 3
    assert spikes.nonzero().tolist() == [[7, 1]]
