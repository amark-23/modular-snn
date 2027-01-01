import pytest
import torch

from modsnn.central import GatedUnit, InstructedMemory
from modsnn.core import Component, simulate


class IdealSwitch(Component):
    """Shows [on, off] of the value that arrived with the last signal."""

    def __init__(self) -> None:
        super().__init__(in_size=2, out_size=2)
        self.marker = torch.nn.Parameter(torch.zeros(1))  # gives the device and dtype

    def initial_state(self, batch_size: int) -> torch.Tensor:
        return torch.zeros(batch_size, 2)

    def forward(self, inputs, state):
        value, signal = inputs[:, :1], inputs[:, 1:]
        shown = torch.cat([value, 1 - value], dim=1)
        state = torch.where(signal > 0, shown, state)
        return state, state


class Silent(Component):
    def initial_state(self, batch_size: int) -> None:
        return None

    def forward(self, inputs, state):
        return inputs.new_zeros(len(inputs), self.out_size), None


def recalled(always_store: bool) -> torch.Tensor:
    """On-outputs of two groups after: store 10, hold, 01 arrives, recall."""
    unit = GatedUnit(IdealSwitch(), Silent(4, 1))
    memory = InstructedMemory(
        IdealSwitch(), unit, Silent(2, 1), groups=2, channels=1, always_store=always_store
    )
    inputs = torch.zeros(20, 1, memory.in_size)  # hold, recall, cue signal, two groups, signal
    inputs[0, 0] = torch.tensor([0, 0, 1, 0, 0, 0])
    inputs[4, 0] = torch.tensor([0, 0, 0, 1, 0, 1])
    inputs[8, 0] = torch.tensor([1, 0, 1, 0, 0, 0])
    inputs[12, 0] = torch.tensor([0, 0, 0, 0, 1, 1])
    inputs[16, 0] = torch.tensor([1, 1, 1, 0, 0, 0])
    return simulate(memory, inputs).spikes[:, 0, 1::2]


def test_recall_returns_the_held_pattern_and_only_when_asked():
    shown = recalled(always_store=False)

    assert shown[:16].sum() == 0
    assert shown[-1].tolist() == [1, 0]


def test_without_hold_the_later_pattern_replaces_it():
    assert recalled(always_store=True)[-1].tolist() == [0, 1]


def test_rejects_a_collector_of_the_wrong_size():
    unit = GatedUnit(IdealSwitch(), Silent(4, 1))
    with pytest.raises(ValueError):
        InstructedMemory(IdealSwitch(), unit, Silent(3, 1), groups=2, channels=1)
