import torch

from modsnn.core import simulate
from modsnn.peripherals import FakeEar
from modsnn.ports import Port

PORT = Port(digits=3)


def test_each_word_sends_its_own_code():
    ear = FakeEar(torch.tensor([[1, 0, 0], [0, 1, FakeEar.BLANK]]), PORT)
    inputs = torch.zeros(40, 1, 2)
    inputs[2, 0, 0] = 1.0
    inputs[22, 0, 1] = 1.0

    lines = simulate(ear, inputs).spikes[:, 0]

    assert lines[2].tolist() == [1, 0, 0, 0, 1, 1, 1, 0]
    assert lines[22].tolist() == [0, 1, 0, 1, 0, 0, 1, 0]
    assert lines[:, PORT.ready].sum() == 2 * PORT.burst_steps
