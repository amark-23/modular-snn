from typing import Any

import torch
from torch import Tensor

from modsnn.core import Component


class Bank(Component):
    """Copies of one block, side by side and without connections between them.

    Every copy reads its own share of the input channels. The last shared_size
    channels go to all copies. Outputs are joined in the order of the copies.

    The copies use the same weights and differ only in their state, so a bank of
    any size holds no more parameters than its block.
    """

    def __init__(self, block: Component, copies: int, shared_size: int = 0) -> None:
        if copies < 1:
            raise ValueError("copies must be at least 1")
        if not 0 <= shared_size < block.in_size:
            raise ValueError("shared_size must be at least 0 and less than the block's in_size")
        own_size = block.in_size - shared_size
        super().__init__(in_size=copies * own_size + shared_size, out_size=copies * block.out_size)
        self.block = block
        self.copies = copies
        self.own_size = own_size

    def initial_state(self, batch_size: int) -> Any:
        return self.block.initial_state(batch_size * self.copies)

    def forward(self, inputs: Tensor, state: Any) -> tuple[Tensor, Any]:
        batch_size = inputs.shape[0]
        split = self.copies * self.own_size
        own = inputs[:, :split].reshape(batch_size * self.copies, self.own_size)
        shared = inputs[:, split:].repeat_interleave(self.copies, dim=0)
        spikes, state = self.block(torch.cat([own, shared], dim=1), state)
        return spikes.reshape(batch_size, self.out_size), state
