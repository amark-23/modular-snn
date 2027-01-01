import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tasks import NOT_SCORED


class SpikeCountLoss(nn.Module):
    """Cross-entropy on spike counts: the correct output neuron should spike the most."""

    def forward(self, spikes: Tensor, labels: Tensor) -> Tensor:
        """spikes is (time, batch, classes) and labels is (batch,)."""
        return F.cross_entropy(spikes.sum(dim=0), labels)


class PatternLoss(nn.Module):
    """Every output neuron answers on or off by itself: on means more spikes than the threshold.

    Silence is a wrong answer for every neuron that should be on, so a silent
    network has a higher loss than one that guesses.
    """

    def __init__(self, threshold: float) -> None:
        super().__init__()
        self.threshold = threshold

    def forward(self, spikes: Tensor, labels: Tensor) -> Tensor:
        """spikes is (time, batch, outputs) and labels is (batch, outputs) with entries 0 or 1."""
        return F.binary_cross_entropy_with_logits(spikes.sum(dim=0) - self.threshold, labels)


def recent_counts(spikes: Tensor, window: int) -> Tensor:
    """Spikes of each output during the last window steps, for every step."""
    total = spikes.cumsum(dim=0)
    earlier = torch.cat([torch.zeros_like(total[:window]), total[:-window]])
    return total - earlier


class HeldValueLoss(nn.Module):
    """At every scored step, an output is on if it spiked more than threshold times recently."""

    def __init__(self, window: int, threshold: float, sharpness: float = 2.0) -> None:
        super().__init__()
        self.window = window
        self.threshold = threshold
        self.sharpness = sharpness

    def forward(self, spikes: Tensor, labels: Tensor) -> Tensor:
        """Both are (time, batch, outputs). Labels are 0, 1 or NOT_SCORED."""
        scored = labels != NOT_SCORED
        logits = self.sharpness * (recent_counts(spikes, self.window) - self.threshold)
        return F.binary_cross_entropy_with_logits(logits[scored], labels[scored])
