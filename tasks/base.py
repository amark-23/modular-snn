from abc import ABC, abstractmethod
from dataclasses import dataclass, replace

import torch
from torch import Tensor

NOT_SCORED = -1.0  # marks labels that the loss and the scores leave out


@dataclass(frozen=True)
class Batch:
    """A set of trials and their correct answers."""

    inputs: Tensor  # spikes, (time, batch, channels)
    labels: Tensor  # correct answers, in the layout that the task defines
    response_start: int = 0  # answers are read from this time step onwards

    def to(self, device: torch.device | str) -> "Batch":
        return replace(self, inputs=self.inputs.to(device), labels=self.labels.to(device))


class Task(ABC):
    """A source of labelled spike trains, for networks with in_size inputs and out_size outputs."""

    def __init__(self, in_size: int, out_size: int) -> None:
        self.in_size = in_size
        self.out_size = out_size

    @abstractmethod
    def sample(self, num_trials: int, generator: torch.Generator) -> Batch:
        """Generate new random trials."""
