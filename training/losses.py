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


class CodeDistanceLoss(nn.Module):
    """Codes of the same label should be alike, and codes of different labels should differ.

    A digit is on above zero and off below. Two codes of the same label may differ in up to
    same_within digits, and two of different labels must differ in other_beyond or more.
    Only pairs that break this count. Outputs well beyond softness count as full digits.

    balance is the weight of a third wish: every digit should be on about as often as off.
    A digit that never changes says nothing about the label.
    """

    def __init__(
        self, same_within: float, other_beyond: float, softness: float, balance: float = 0.0
    ) -> None:
        super().__init__()
        if not 0 <= same_within < other_beyond or softness <= 0:
            raise ValueError("same_within must be below other_beyond, and softness positive")
        self.same_within = same_within
        self.other_beyond = other_beyond
        self.softness = softness
        self.balance = balance

    def forward(self, outputs: Tensor, labels: Tensor) -> Tensor:
        """outputs is (time, batch, digits), of which the last step counts. labels is (batch,)."""
        codes = torch.tanh(outputs[-1] / self.softness)
        digits = codes.shape[1]
        distances = (digits - codes @ codes.T) / 2
        same = labels[:, None] == labels[None, :]
        pairs = ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
        too_far = F.relu(distances[same & pairs] - self.same_within) / digits
        too_near = F.relu(self.other_beyond - distances[~same]) / digits
        pair_loss = self._mean_square(too_far) + self._mean_square(too_near)
        return pair_loss + self.balance * self._imbalance(outputs[-1])

    def _imbalance(self, outputs: Tensor) -> Tensor:
        """0 if every digit is on and off equally often, near 1 if no digit ever changes."""
        scaled = outputs / self.softness
        # Flattens more slowly than tanh, so that digits with very large outputs still learn
        return (scaled / (1 + scaled.abs())).mean(dim=0).square().mean()

    @staticmethod
    def _mean_square(excess: Tensor) -> Tensor:
        return excess.square().sum() / (excess > 0).sum().clamp(min=1)
