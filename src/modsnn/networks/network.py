from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from torch import Tensor, nn

from modsnn.core import Component
from modsnn.networks.connection import Connection


@dataclass(frozen=True)
class NetworkState:
    """State and latest spikes of every component, by name."""

    components: dict[str, Any]
    spikes: dict[str, Tensor]


class Network(Component):
    """Named components wired by connections.

    Spikes take one time step to cross a connection. All components can
    therefore update together, and any wiring is valid, loops included.
    """

    def __init__(
        self,
        components: Mapping[str, Component],
        connections: Sequence[Connection],
        input_to: str,
        output_from: str,
    ) -> None:
        self._validate(components, connections, input_to, output_from)
        super().__init__(
            in_size=components[input_to].in_size,
            out_size=components[output_from].out_size,
        )
        self.components = nn.ModuleDict(components)
        self.connections = nn.ModuleList(connections)
        self.input_to = input_to
        self.output_from = output_from

    @staticmethod
    def _validate(
        components: Mapping[str, Component],
        connections: Sequence[Connection],
        input_to: str,
        output_from: str,
    ) -> None:
        used = {input_to, output_from}
        used.update(name for c in connections for name in (c.source, c.target))
        unknown = used - set(components)
        if unknown:
            raise ValueError(f"unknown components: {sorted(unknown)}")
        for c in connections:
            sent, expected = components[c.source].out_size, components[c.target].in_size
            if sent != expected:
                raise ValueError(
                    f"{c.source} sends {sent} channels but {c.target} expects {expected}"
                )

    def initial_state(self, batch_size: int) -> NetworkState:
        reference = self._reference_tensor()
        return NetworkState(
            components={n: c.initial_state(batch_size) for n, c in self.components.items()},
            spikes={
                n: reference.new_zeros(batch_size, c.out_size) for n, c in self.components.items()
            },
        )

    def forward(self, inputs: Tensor, state: NetworkState) -> tuple[Tensor, NetworkState]:
        next_states, next_spikes = {}, {}
        for name, component in self.components.items():
            received = self._gather(name, inputs, state)
            next_spikes[name], next_states[name] = component(received, state.components[name])
        return next_spikes[self.output_from], NetworkState(next_states, next_spikes)

    def _gather(self, name: str, inputs: Tensor, state: NetworkState) -> Tensor:
        """Sum the external input and the gated spikes that reach one component."""
        if name == self.input_to:
            total = inputs
        else:
            total = inputs.new_zeros(inputs.shape[0], self.components[name].in_size)
        for connection in self.connections:
            if connection.target == name:
                total = total + connection(state.spikes[connection.source])
        return total

    def _reference_tensor(self) -> Tensor:
        """Any floating-point tensor of the network, which carries its device and dtype."""
        tensors = (*self.parameters(), *self.buffers())
        return next(t for t in tensors if t.is_floating_point())
