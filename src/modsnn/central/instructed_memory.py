from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from modsnn.central.gated_unit import GatedUnit
from modsnn.core import Component
from modsnn.networks.bank import Bank


@dataclass(frozen=True)
class InstructedMemoryState:
    """State of every part, and the spikes that cross to another part on the next step."""

    instruction: Any
    units: Any
    collector: Any
    bits: Tensor  # outputs of the instruction memory
    different: Tensor  # outputs of the comparators


class InstructedMemory(Component):
    """A memory for patterns that stores, holds and recalls as a brief cue tells it to.

    The instruction consists of two bits, each kept by one copy of a switch whose
    outputs are [on, off]:

    - hold: the gate of the pattern memory is open only while this bit is off
    - recall: the content of the pattern memory leaves only while this bit is on

    The input is [value of hold, value of recall, signal of the cue, groups, signal of a
    pattern]. The output is [different, then on and off of every recalled group].
    """

    HOLD_OFF, RECALL_ON = 1, 2  # positions among the outputs of the two switches

    def __init__(
        self,
        switch: Component,
        unit: GatedUnit,
        collector: Component,
        groups: int,
        channels: int,
        always_store: bool = False,
    ) -> None:
        """channels is the number of wires per group and signal. always_store ignores hold."""
        instruction = Bank(switch, copies=2, shared_size=channels)
        units = Bank(unit, copies=groups, shared_size=channels + 1)
        if collector.in_size != groups:
            raise ValueError("the collector must read one channel per group")
        super().__init__(
            in_size=instruction.in_size + units.in_size - 1,
            out_size=collector.out_size + groups * switch.out_size,
        )
        self.instruction = instruction
        self.units = units
        self.collector = collector
        self.groups = groups
        self.always_store = always_store

    def initial_state(self, batch_size: int) -> InstructedMemoryState:
        reference = next(self.parameters())
        return InstructedMemoryState(
            instruction=self.instruction.initial_state(batch_size),
            units=self.units.initial_state(batch_size),
            collector=self.collector.initial_state(batch_size),
            bits=reference.new_zeros(batch_size, self.instruction.out_size),
            different=reference.new_zeros(batch_size, self.groups),
        )

    def forward(
        self, inputs: Tensor, state: InstructedMemoryState
    ) -> tuple[Tensor, InstructedMemoryState]:
        cue = inputs[:, : self.instruction.in_size]
        patterns = inputs[:, self.instruction.in_size :]
        bits, instruction = self.instruction(cue, state.instruction)

        store = state.bits[:, self.HOLD_OFF].unsqueeze(1)
        if self.always_store:
            store = torch.ones_like(store)
        outputs, units = self.units(torch.cat([patterns, store], dim=1), state.units)
        by_group = outputs.reshape(len(inputs), self.groups, -1)
        different, held = by_group[:, :, 0], by_group[:, :, 1:]

        answer, collector = self.collector(state.different, state.collector)
        recall = state.bits[:, self.RECALL_ON].reshape(-1, 1, 1)
        spikes = torch.cat([answer, (held * recall).flatten(start_dim=1)], dim=1)
        return spikes, InstructedMemoryState(instruction, units, collector, bits, different)
