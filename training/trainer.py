import math
from dataclasses import dataclass

import torch
from torch import nn

from modsnn.core import Component, simulate
from tasks import Task


@dataclass(frozen=True)
class TrainingConfig:
    updates: int
    batch_size: int
    learning_rate: float
    max_gradient_norm: float | None = None  # larger gradients are scaled down to this


class Trainer:
    """Trains a component on freshly generated trials with backpropagation through time."""

    def __init__(
        self,
        model: Component,
        task: Task,
        loss: nn.Module,
        config: TrainingConfig,
        generator: torch.Generator,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.task = task
        self.loss = loss
        self.config = config
        self.generator = generator
        self.device = device
        trainable = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam(trainable, lr=config.learning_rate)

    def set_learning_rate(self, learning_rate: float) -> None:
        """Replace the learning rate from here on."""
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

    def train(self) -> list[float]:
        """Run every update and return the loss of each one."""
        return [self.update() for _ in range(self.config.updates)]

    def update(self) -> float:
        batch = self.task.sample(self.config.batch_size, self.generator).to(self.device)
        response = simulate(self.model, batch.inputs).spikes[batch.response_start :]
        loss = self.loss(response, batch.labels)
        if not math.isfinite(loss.item()):
            raise FloatingPointError("The loss is no longer a finite number. Lower learning_rate.")
        self.optimizer.zero_grad()
        loss.backward()
        if self.config.max_gradient_norm is not None:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_gradient_norm)
        self.optimizer.step()
        return loss.item()
