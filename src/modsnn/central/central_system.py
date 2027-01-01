from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from modsnn.central.gated_unit import GatedUnit
from modsnn.central.port_reader import PortReader
from modsnn.core import Component
from modsnn.networks import Bank
from modsnn.ports import Port, PortWriter


@dataclass(frozen=True)
class CentralState:
    """State of every part, and the spikes that cross to another part on the next step."""

    instruction: Any
    units: Any
    counter: Any
    writer: Any
    bits: Tensor  # outputs of the instruction memory
    different: Tensor  # outputs of the comparators, one per digit


class CentralSystem(Component):
    """Stores, holds, compares and recalls the items that arrive at its ports.

    It knows only the port, and not what the digits mean or which module sends them.
    Items from all input ports go to the same memory, so one sense may speak at a time.

    The instruction is as in InstructedMemory: one switch for hold and one for recall.
    The input is [value of hold, value of recall, signal of the cue, input ports]. The
    output is [different, output port]. A recall sends the kept item once.
    """

    HOLD_OFF, RECALL_ON = 1, 2  # positions among the outputs of the two switches

    def __init__(
        self,
        switch: Component,
        unit: GatedUnit,
        counter: Component,
        port: Port,
        num_ports: int,
        channels: int,
        fan_out: int,
    ) -> None:
        """counter reads the comparators of all digits and decides whether items differ."""
        if counter.in_size != port.digits:
            raise ValueError("the counter must read one channel per digit")
        instruction = Bank(switch, copies=2, shared_size=channels)
        super().__init__(
            in_size=instruction.in_size + num_ports * port.size,
            out_size=counter.out_size + port.size,
        )
        self.instruction = instruction
        self.reader = PortReader(port, channels, fan_out)
        self.units = Bank(unit, copies=port.digits, shared_size=1)
        self.counter = counter
        self.writer = PortWriter(port)
        self.port = port
        self.num_ports = num_ports

    def initial_state(self, batch_size: int) -> CentralState:
        reference = next(self.parameters())
        return CentralState(
            instruction=self.instruction.initial_state(batch_size),
            units=self.units.initial_state(batch_size),
            counter=self.counter.initial_state(batch_size),
            writer=self.writer.initial_state(batch_size),
            bits=reference.new_zeros(batch_size, self.instruction.out_size),
            different=reference.new_zeros(batch_size, self.port.digits),
        )

    def forward(self, inputs: Tensor, state: CentralState) -> tuple[Tensor, CentralState]:
        cue = inputs[:, : self.instruction.in_size]
        ports = inputs[:, self.instruction.in_size :]
        lines = ports.reshape(len(inputs), self.num_ports, self.port.size).amax(dim=1)
        bits, instruction = self.instruction(cue, state.instruction)

        store = state.bits[:, self.HOLD_OFF].unsqueeze(1)
        outputs, units = self.units(torch.cat([self.reader(lines), store], dim=1), state.units)
        by_digit = outputs.reshape(len(inputs), self.port.digits, 3)
        different, on, off = by_digit.unbind(dim=2)

        answer, counter = self.counter(state.different, state.counter)
        recall = state.bits[:, self.RECALL_ON].unsqueeze(1)
        sent, writer = self.writer(torch.cat([on, off, recall], dim=1), state.writer)
        next_state = CentralState(instruction, units, counter, writer, bits, different)
        return torch.cat([answer, sent], dim=1), next_state
