from dataclasses import dataclass
from typing import Any

import torch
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
    steps that follow a spike of its neuron, and silence otherwise.

    The input is [channels of the selector alone, channels of the block]. The selector
    also reads the last channels of the block, as many as it needs beyond its own.

    The copies share their weights, as in a Bank. Outputs are joined in the order of
    the copies.
    """

    def __init__(self, selector: Component, block: Component, selector_only: int = 0) -> None:
        """selector_only is the number of channels that the copies do not receive."""
        if not 0 <= selector_only <= selector.in_size:
            raise ValueError("selector_only must be between 0 and the selector's in_size")
        if selector.in_size - selector_only > block.in_size:
            raise ValueError("the selector cannot share more channels than the block has")
        bank = Bank(block, copies=selector.out_size)
        super().__init__(in_size=selector_only + block.in_size, out_size=bank.out_size)
        self.selector = selector
        self.bank = bank
        self.selector_only = selector_only
        self.shared_from = self.in_size - (selector.in_size - selector_only)

    def initial_state(self, batch_size: int) -> RouterState:
        reference = next(self.parameters())
        return RouterState(
            selector=self.selector.initial_state(batch_size),
            copies=self.bank.initial_state(batch_size),
            gates=reference.new_zeros(batch_size, self.selector.out_size),
        )

    def forward(self, inputs: Tensor, state: RouterState) -> tuple[Tensor, RouterState]:
        to_block = inputs[:, self.selector_only :]
        gated = to_block.unsqueeze(1) * state.gates.unsqueeze(2)  # (batch, copies, channels)
        spikes, copies = self.bank(gated.flatten(start_dim=1), state.copies)
        to_selector = [inputs[:, : self.selector_only], inputs[:, self.shared_from :]]
        gates, selector = self.selector(torch.cat(to_selector, dim=1), state.selector)
        return spikes, RouterState(selector, copies, gates)
