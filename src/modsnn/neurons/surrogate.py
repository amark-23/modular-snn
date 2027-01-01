from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn


class SpikeFunction(nn.Module, ABC):
    """A hard threshold in the forward pass with a smooth gradient in the backward pass."""

    @abstractmethod
    def forward(self, distance: Tensor) -> Tensor:
        """Return 1 where distance (membrane minus threshold) is at least 0, else 0."""


class _FastSigmoidSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, distance: Tensor, slope: float) -> Tensor:
        ctx.save_for_backward(distance)
        ctx.slope = slope
        return (distance >= 0).to(distance.dtype)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, None]:
        (distance,) = ctx.saved_tensors
        return grad_output / (1.0 + ctx.slope * distance.abs()) ** 2, None


class FastSigmoid(SpikeFunction):
    """Gradient 1 / (1 + slope * |distance|)^2, largest at the threshold."""

    def __init__(self, slope: float = 25.0) -> None:
        super().__init__()
        self.slope = slope

    def forward(self, distance: Tensor) -> Tensor:
        return _FastSigmoidSpike.apply(distance, self.slope)
