import torch
from torch import Tensor

from tasks.base import Batch, Task
from tasks.bursts import draw_spikes, in_burst

NOT_SCORED = -1.0


class ValueStreamTask(Task):
    """Show the value that was stored last, for a stream of values on one channel group.

    A store signal marks each new value. The group bursts with the signal if the
    value is on, and stays quiet if it is off. Output 0 must be active while the
    value is on and output 1 while it is off. Before the first value both are quiet.

    Labels are given for every step, (time, batch, 2). They are NOT_SCORED for
    settle_steps after the start of each new value.
    """

    def __init__(
        self,
        num_values: int,
        gap_range: tuple[int, int],
        settle_steps: int,
        lead_steps: int = 30,
        lead_jitter: int = 20,
        channels: int = 8,
        burst_steps: int = 5,
        burst_probability: float = 0.5,
        background_probability: float = 0.02,
    ) -> None:
        """gap_range bounds the steps from the start of one value to the start of the next."""
        super().__init__(in_size=2 * channels, out_size=2)
        if not settle_steps < gap_range[0] <= gap_range[1]:
            raise ValueError("gaps must be longer than settle_steps, and the shortest comes first")
        if burst_steps > gap_range[0]:
            raise ValueError("gaps must be at least burst_steps")
        self.num_values = num_values
        self.gap_range = gap_range
        self.settle_steps = settle_steps
        self.lead_steps = lead_steps
        self.lead_jitter = lead_jitter
        self.channels = channels
        self.burst_steps = burst_steps
        self.burst_probability = burst_probability
        self.background_probability = background_probability

    def sample(self, num_trials: int, generator: torch.Generator) -> Batch:
        shape = (num_trials, self.num_values)
        values = torch.randint(2, shape, generator=generator).bool()
        gaps = torch.randint(self.gap_range[0], self.gap_range[1] + 1, shape, generator=generator)
        jitter = torch.randint(self.lead_jitter + 1, (num_trials, 1), generator=generator)
        starts = self.lead_steps + jitter + gaps.cumsum(dim=1) - gaps[:, :1]
        num_steps = self.lead_steps + self.lead_jitter + self.num_values * self.gap_range[1]
        return self.build(values, starts, num_steps, generator)

    def build(
        self, values: Tensor, starts: Tensor, num_steps: int, generator: torch.Generator
    ) -> Batch:
        """Make trials with the given values and the steps at which they arrive, (batch, values)."""
        elapsed = torch.arange(num_steps).reshape(-1, 1, 1) - starts  # (time, batch, values)
        arriving = in_burst(elapsed, self.burst_steps)
        bursting = torch.stack([(arriving & values).any(dim=2), arriving.any(dim=2)], dim=2)
        inputs = draw_spikes(
            bursting,
            self.channels,
            self.burst_probability,
            self.background_probability,
            generator,
        )

        arrived = (elapsed >= 0).sum(dim=2)  # how many values have arrived so far
        latest = (arrived - 1).clamp(min=0)
        current = values.gather(1, latest.T).T & (arrived > 0)
        labels = torch.stack([current, ~current & (arrived > 0)], dim=2).float()
        settling = in_burst(elapsed, self.settle_steps).any(dim=2)
        labels[settling] = NOT_SCORED
        return Batch(inputs, labels)
