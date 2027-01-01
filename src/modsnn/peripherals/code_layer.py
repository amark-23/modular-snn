import math

import torch
from torch import Tensor, nn

from modsnn.core import Component


class CodeLayer(Component):
    """One leaky sum per digit. The sums never spike.

    The output is the sums themselves: a digit is on if its sum is above zero.
    """

    def __init__(self, in_size: int, digits: int, time_constant: float) -> None:
        super().__init__(in_size=in_size, out_size=digits)
        if time_constant <= 0:
            raise ValueError("time_constant must be positive")
        self.synapses = nn.Linear(in_size, digits)
        self.register_buffer("decay", torch.tensor(math.exp(-1.0 / time_constant)))

    def initial_state(self, batch_size: int) -> Tensor:
        return self.decay.new_zeros(batch_size, self.out_size)

    def forward(self, inputs: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        sums = self.decay * state + self.synapses(inputs)
        return sums, sums
