from abc import ABC, abstractmethod
from typing import Any

from torch import Tensor, nn


class Component(nn.Module, ABC):
    """Anything that advances one time step: a neuron population, a module or a network.

    State is passed in and returned, so a component holds parameters only and
    the same instance can run several independent simulations.
    """

    def __init__(self, in_size: int, out_size: int) -> None:
        super().__init__()
        self.in_size = in_size
        self.out_size = out_size

    @abstractmethod
    def initial_state(self, batch_size: int) -> Any:
        """Return the resting state for a batch."""

    @abstractmethod
    def forward(self, inputs: Tensor, state: Any) -> tuple[Tensor, Any]:
        """Map inputs (batch, in_size) and state to spikes (batch, out_size) and the next state."""
