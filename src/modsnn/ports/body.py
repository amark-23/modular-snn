from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from modsnn.core import Component
from modsnn.ports.port import Port


@dataclass(frozen=True)
class BodyState:
    """State of the central system and of every plugged-in sense, by port number."""

    central: Any
    senses: dict[int, Any]
    lines: dict[int, Tensor]  # what each sense sent on the last step


class Body(Component):
    """A central system with ports for senses, which can be plugged in and out.

    The central system reads [instructions, lines of port 0, lines of port 1, ...]. An
    empty port is silent. Lines take one step from a sense to the central system.

    The input of the body is [instructions, input of each plugged-in sense in the order
    of the ports]. Its output is that of the central system. Senses can be changed
    between steps: a state from before the change stays valid, and a new sense starts
    from rest.
    """

    def __init__(self, central: Component, port: Port, num_ports: int) -> None:
        instruction_size = central.in_size - num_ports * port.size
        if instruction_size < 0:
            raise ValueError("the central system has too few channels for the ports")
        super().__init__(in_size=instruction_size, out_size=central.out_size)
        self.central = central
        self.port = port
        self.num_ports = num_ports
        self.instruction_size = instruction_size
        self.senses = nn.ModuleDict()

    def plug(self, number: int, sense: Component) -> None:
        """Connect a sense to a port. A sense that is already there is replaced."""
        if not 0 <= number < self.num_ports:
            raise ValueError(f"there is no port {number}")
        if sense.out_size != self.port.size:
            raise ValueError("the sense does not fit the port")
        self.senses[str(number)] = sense
        self._update_size()

    def unplug(self, number: int) -> None:
        del self.senses[str(number)]
        self._update_size()

    def _update_size(self) -> None:
        self.in_size = self.instruction_size + sum(s.in_size for s in self.senses.values())

    def _plugged(self) -> list[tuple[int, Component]]:
        return sorted((int(number), sense) for number, sense in self.senses.items())

    def initial_state(self, batch_size: int) -> BodyState:
        return BodyState(central=self.central.initial_state(batch_size), senses={}, lines={})

    def forward(self, inputs: Tensor, state: BodyState) -> tuple[Tensor, BodyState]:
        batch_size, used = len(inputs), self.instruction_size
        senses, sent = {}, {}
        for number, sense in self._plugged():
            own = inputs[:, used : used + sense.in_size]
            used += sense.in_size
            before = state.senses.get(number)
            if before is None:
                before = sense.initial_state(batch_size)
            sent[number], senses[number] = sense(own, before)

        silence = inputs.new_zeros(batch_size, self.port.size)
        received = [
            state.lines.get(n, silence) if n in senses else silence for n in range(self.num_ports)
        ]
        instructions = inputs[:, : self.instruction_size]
        spikes, central = self.central(torch.cat([instructions, *received], dim=1), state.central)
        return spikes, BodyState(central, senses, sent)
