from dataclasses import dataclass

import torch
from torch import Tensor

from modsnn.core import Component
from modsnn.ports.port import Port


@dataclass(frozen=True)
class WriterState:
    remaining: Tensor  # steps left in the current burst, (batch, 1)
    quiet: Tensor  # steps since the last trigger, (batch, 1)


class PortWriter(Component):
    """Sends digits through a port as one burst each time it is triggered. Set by hand.

    The input is [on of every digit, off of every digit, trigger]. A trigger that stays
    active sends only once. The writer sends again after the trigger has been silent
    for rearm_steps.
    """

    def __init__(self, port: Port, rearm_steps: int = 10) -> None:
        super().__init__(in_size=2 * port.digits + 1, out_size=port.size)
        self.port = port
        self.rearm_steps = rearm_steps
        self.register_buffer("reference", torch.zeros(1))  # gives the device and dtype

    def initial_state(self, batch_size: int) -> WriterState:
        return WriterState(
            remaining=self.reference.new_zeros(batch_size, 1),
            quiet=self.reference.new_full((batch_size, 1), self.rearm_steps),
        )

    def forward(self, inputs: Tensor, state: WriterState) -> tuple[Tensor, WriterState]:
        digits, trigger = inputs[:, :-1], inputs[:, -1:] > 0
        begins = trigger & (state.quiet >= self.rearm_steps)
        remaining = torch.where(
            begins,
            torch.full_like(state.remaining, self.port.burst_steps),
            (state.remaining - 1).clamp(min=0),
        )
        sending = (remaining > 0).to(inputs.dtype)
        unused = inputs.new_zeros(len(inputs), 1 + self.port.details)
        lines = torch.cat([digits * sending, sending, unused], dim=1)
        quiet = torch.where(trigger, torch.zeros_like(state.quiet), state.quiet + 1)
        return lines, WriterState(remaining, quiet)
