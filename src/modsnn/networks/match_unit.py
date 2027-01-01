from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from modsnn.core import Component


@dataclass(frozen=True)
class MatchState:
    """State of both blocks, and the memory's spikes that reach the comparator next."""

    memory: Any
    comparator: Any
    held: Tensor


class MatchUnit(Component):
    """A memory and a comparator for one input group. It spikes when the two disagree.

    The input is [wires to the memory, wires to the comparator, signal wires]. The
    signal goes to both. The comparator also receives what the memory holds.
    """

    def __init__(
        self, memory: Component, comparator: Component, channels: int, signal_channels: int
    ) -> None:
        """channels is the number of wires of the group."""
        if memory.in_size != channels + signal_channels:
            raise ValueError("the memory must read the group's wires and the signal wires")
        if comparator.in_size != memory.out_size + channels + signal_channels:
            raise ValueError("the comparator must read the memory, the group and the signal wires")
        super().__init__(in_size=2 * channels + signal_channels, out_size=comparator.out_size)
        self.memory = memory
        self.comparator = comparator
        self.split_sizes = [channels, channels, signal_channels]

    def initial_state(self, batch_size: int) -> MatchState:
        reference = next(self.parameters())
        return MatchState(
            memory=self.memory.initial_state(batch_size),
            comparator=self.comparator.initial_state(batch_size),
            held=reference.new_zeros(batch_size, self.memory.out_size),
        )

    def forward(self, inputs: Tensor, state: MatchState) -> tuple[Tensor, MatchState]:
        to_memory, to_comparator, signal = inputs.split(self.split_sizes, dim=1)
        held, memory_state = self.memory(torch.cat([to_memory, signal], dim=1), state.memory)
        spikes, comparator_state = self.comparator(
            torch.cat([state.held, to_comparator, signal], dim=1), state.comparator
        )
        return spikes, MatchState(memory_state, comparator_state, held)
