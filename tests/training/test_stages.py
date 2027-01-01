import torch
from torch import nn

from training import train_to_target


class CountingTrainer:
    """Every update adds one to the only weight."""

    def __init__(self) -> None:
        self.model = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.model.weight)

    def update(self) -> float:
        with torch.no_grad():
            self.model.weight += 1
        return 0.0


def best_at_two(model, trials) -> tuple[float, float]:
    return 1 - abs(model.weight.item() - 2) / 10, 0.0


def train(keep_best: bool) -> tuple[float, float]:
    trainer = CountingTrainer()
    _, accuracy = train_to_target(
        trainer, None, best_at_two, target=2.0, updates=4, report_every=1, keep_best=keep_best
    )
    return trainer.model.weight.item(), round(accuracy, 3)


def test_best_weights_are_kept():
    assert train(keep_best=True) == (2.0, 1.0)


def test_last_weights_can_be_kept_instead():
    assert train(keep_best=False) == (4.0, 0.8)
