import pytest
import torch

from modsnn.core import Component, simulate
from modsnn.ports import Body, Port

PORT = Port(digits=1)


class Echo(Component):
    """Returns its input."""

    def __init__(self, size: int) -> None:
        super().__init__(in_size=size, out_size=size)

    def initial_state(self, batch_size: int) -> int:
        return 0

    def forward(self, inputs, state):
        return inputs, state + 1


def build_body() -> Body:
    """One instruction channel and two ports. The central system repeats what it receives."""
    return Body(Echo(1 + 2 * PORT.size), PORT, num_ports=2)


def test_a_sense_reaches_its_own_port_one_step_later():
    body = build_body()
    body.plug(1, Echo(PORT.size))
    inputs = torch.zeros(5, 1, body.in_size)
    inputs[2, 0, 1] = 1.0  # first channel of the sense

    received = simulate(body, inputs).spikes[:, 0]

    assert received.nonzero().tolist() == [[3, 1 + PORT.size]]


def test_plugging_changes_the_input_size():
    body = build_body()
    assert body.in_size == 1
    body.plug(0, Echo(PORT.size))
    assert body.in_size == 1 + PORT.size
    body.unplug(0)
    assert body.in_size == 1


def test_senses_can_change_between_steps():
    body = build_body()
    body.plug(0, Echo(PORT.size))
    _, state = body(torch.ones(1, body.in_size), body.initial_state(1))

    body.unplug(0)
    unplugged, state = body(torch.zeros(1, body.in_size), state)
    body.plug(0, Echo(PORT.size))
    _, state = body(torch.zeros(1, body.in_size), state)

    assert unplugged.sum() == 0
    assert state.central == 3  # the central system never restarted
    assert state.senses[0] == 1  # the new sense started from rest


def test_rejects_a_sense_that_does_not_fit():
    with pytest.raises(ValueError):
        build_body().plug(0, Echo(PORT.size + 1))
    with pytest.raises(ValueError):
        build_body().plug(2, Echo(PORT.size))
