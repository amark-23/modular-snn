from dataclasses import dataclass
from typing import Any

from torch import Tensor

from modsnn.core import Component
from modsnn.networks.bank import Bank


@dataclass(frozen=True)
class RouterState:
    """State of the selector and the copies, and the gates for the next step."""

    selector: Any
    copies: Any
    gates: Tensor


class Router(Component):
    """Copies of one block behind gates, and a selector that opens the gates.

    The selector has one output neuron per copy. A copy receives the input only at
    steps that follow a spike of its neuron, and silence otherwise. The selector reads
    the last selector.in_size channels of the input.

    The copies share their weights, as in a Bank. Outputs are joined in the order of
    the copies.
    """

    def __init__(self, selector: Component, block: Component) -> None:
        if selector.in_size > block.in_size:
            raise ValueError("the selector cannot read more channels than the block")
        bank = Bank(block, copies=selector.out_size)
        super().__init__(in_size=block.in_size, out_size=bank.out_size)
        self.selector = selector
        self.bank = bank

    def initial_state(self, batch_size: int) -> RouterState:
        reference = next(self.parameters())
        return RouterState(
            selector=self.selector.initial_state(batch_size),
            copies=self.bank.initial_state(batch_size),
            gates=reference.new_zeros(batch_size, self.selector.out_size),
        )

    def forward(self, inputs: Tensor, state: RouterState) -> tuple[Tensor, RouterState]:
        gated = inputs.unsqueeze(1) * state.gates.unsqueeze(2)  # (batch, copies, channels)
        spikes, copies = self.bank(gated.flatten(start_dim=1), state.copies)
        gates, selector = self.selector(
            inputs[:, self.in_size - self.selector.in_size :], state.selector
        )
        return spikes, RouterState(selector, copies, gates)
