import torch

from modsnn.core import simulate
from modsnn.ports import Port, PortWriter

PORT = Port(digits=2)


def lines(trigger_steps: list[int]) -> torch.Tensor:
    """Lines sent for the digits [on, off], with triggers at the given steps."""
    inputs = torch.zeros(40, 1, 5)
    inputs[:, 0, [0, 3]] = 1.0
    inputs[trigger_steps, 0, 4] = 1.0
    return simulate(PortWriter(PORT), inputs).spikes[:, 0]


def test_one_trigger_sends_one_burst():
    sent = lines([3])

    assert sent[:, PORT.ready].nonzero().flatten().tolist() == [3, 4, 5, 6, 7]
    assert sent[4].tolist() == [1, 0, 0, 1, 1, 0]
    assert sent[[*range(3), *range(8, 40)]].sum() == 0


def test_a_lasting_trigger_sends_once():
    assert lines(list(range(3, 40)))[:, PORT.ready].sum() == 5


def test_sends_again_after_a_pause():
    assert lines([3, 25])[:, PORT.ready].sum() == 10
