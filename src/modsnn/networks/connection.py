import torch
from torch import Tensor, nn


class Connection(nn.Module):
    """A directed spike pathway between two named components, scaled by a gate.

    A gate of 1 passes every spike and a gate of 0 blocks them all.
    """

    def __init__(self, source: str, target: str, gate: float = 1.0) -> None:
        super().__init__()
        self.source = source
        self.target = target
        self.register_buffer("gate", torch.tensor(float(gate)))

    def set_gate(self, value: float) -> None:
        self.gate.fill_(value)

    def forward(self, spikes: Tensor) -> Tensor:
        return self.gate * spikes
