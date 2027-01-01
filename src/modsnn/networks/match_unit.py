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

    With routed wires the input is [wires to the memory, wires to the comparator, signal
    wires]. Otherwise it is [wires, signal wires], and both blocks receive all of them.
    The comparator also receives what the memory holds.
    """

    def __init__(
        self,
        memory: Component,
        comparator: Component,
        channels: int,
        signal_channels: int,
        routed: bool = True,
    ) -> None:
        """channels is the number of wires of the group."""
        if memory.in_size != channels + signal_channels:
            raise ValueError("the memory must read the group's wires and the signal wires")
        if comparator.in_size != memory.out_size + channels + signal_channels:
            raise ValueError("the comparator must read the memory, the group and the signal wires")
        super().__init__(
            in_size=(2 if routed else 1) * channels + signal_channels,
            out_size=comparator.out_size,
        )
        self.memory = memory
        self.comparator = comparator
        self.channels = channels
        self.routed = routed

    def initial_state(self, batch_size: int) -> MatchState:
        reference = next(self.parameters())
        return MatchState(
            memory=self.memory.initial_state(batch_size),
            comparator=self.comparator.initial_state(batch_size),
            held=reference.new_zeros(batch_size, self.memory.out_size),
        )

    def forward(self, inputs: Tensor, state: MatchState) -> tuple[Tensor, MatchState]:
        to_memory = to_comparator = inputs[:, : self.channels]
        signal = inputs[:, self.channels :]
        if self.routed:
            to_comparator, signal = signal[:, : self.channels], signal[:, self.channels :]
        held, memory_state = self.memory(torch.cat([to_memory, signal], dim=1), state.memory)
        spikes, comparator_state = self.comparator(
            torch.cat([state.held, to_comparator, signal], dim=1), state.comparator
        )
        return spikes, MatchState(memory_state, comparator_state, held)
