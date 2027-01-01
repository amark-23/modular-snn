import torch
from torch import Tensor
from torch.nn.functional import one_hot

from tasks.base import Batch, Task
from tasks.bursts import draw_spikes, in_burst, random_starts
from tasks.value_stream import NOT_SCORED


class TurnTask(Task):
    """Show whose turn it is. Every burst of the signal passes the turn to the next output.

    The turn must not move while the burst lasts, so that it still holds for the item
    that the signal announces. The first output has the first turn.

    Labels are (time, batch, num_outputs). They keep the old turn for the first
    kept_steps of a burst and show the new one from settle_steps on. Steps in between
    are NOT_SCORED, and so are the first settle_steps of a trial.
    """

    def __init__(
        self,
        num_signals: int,
        gap_range: tuple[int, int],
        kept_steps: int,
        settle_steps: int,
        num_outputs: int = 2,
        lead_steps: int = 30,
        lead_jitter: int = 20,
        channels: int = 8,
        burst_steps: int = 5,
        burst_probability: float = 0.5,
        background_probability: float = 0.02,
        silence_probability: float = 0.0,
    ) -> None:
        """gap_range bounds the steps from the start of one signal to the start of the next.

        silence_probability is the chance that a pause between two signals has no
        background spikes at all. The time before the first signal counts as a pause.
        """
        super().__init__(in_size=channels, out_size=num_outputs)
        if not burst_steps <= kept_steps <= settle_steps <= gap_range[0] <= gap_range[1]:
            raise ValueError(
                "need burst_steps <= kept_steps <= settle_steps <= both gaps, in order"
            )
        if settle_steps > lead_steps:
            raise ValueError("lead_steps must be at least settle_steps")
        self.num_signals = num_signals
        self.gap_range = gap_range
        self.kept_steps = kept_steps
        self.settle_steps = settle_steps
        self.lead_steps = lead_steps
        self.lead_jitter = lead_jitter
        self.burst_steps = burst_steps
        self.burst_probability = burst_probability
        self.background_probability = background_probability
        self.silence_probability = silence_probability

    def sample(self, num_trials: int, generator: torch.Generator) -> Batch:
        starts = random_starts(
            num_trials,
            self.num_signals,
            self.gap_range,
            self.lead_steps,
            self.lead_jitter,
            generator,
        )
        num_steps = self.lead_steps + self.lead_jitter + self.num_signals * self.gap_range[1]
        return self.build(starts, num_steps, generator)

    def build(self, starts: Tensor, num_steps: int, generator: torch.Generator) -> Batch:
        """Make trials from the steps at which the signals start, (batch, signals)."""
        elapsed = torch.arange(num_steps).reshape(-1, 1, 1) - starts  # (time, batch, signals)
        bursting = in_burst(elapsed, self.burst_steps).any(dim=2, keepdim=True)
        inputs = draw_spikes(
            bursting,
            self.in_size,
            self.burst_probability,
            self.background_probability,
            generator,
        )
        if self.silence_probability > 0:
            pauses = (len(starts), self.num_signals + 1)
            silent = torch.rand(pauses, generator=generator) < self.silence_probability
            current = (elapsed >= 0).sum(dim=2)  # number of signals so far: (time, batch)
            inputs = inputs * (bursting | ~silent.gather(1, current.T).T.unsqueeze(2))

        passed = (elapsed >= self.kept_steps).sum(dim=2)
        labels = one_hot(passed % self.out_size, self.out_size).float()
        moving = (elapsed >= self.kept_steps) & (elapsed < self.settle_steps)
        labels[moving.any(dim=2)] = NOT_SCORED
        labels[: self.settle_steps] = NOT_SCORED
        return Batch(inputs, labels)
