import torch

from tasks.base import Batch, Task


class SpikeOrderTask(Task):
    """Two channel groups each produce one burst. Which group came first?

    Label 0 means A before B, and label 1 means B before A. Both orders have the
    same spike-count statistics, so only timing carries the answer.

    Trials open with lead_steps of background activity. Neurons start at rest, and
    without this lead-in the settling of their membrane reveals the time since the
    trial began, which gives the order away. Use several time constants.
    """

    def __init__(
        self,
        gap: int,
        lead_steps: int,
        channels_per_group: int = 16,
        burst_steps: int = 3,
        burst_probability: float = 0.5,
        background_probability: float = 0.02,
        onset_window: int = 20,
        tail_steps: int = 5,
    ) -> None:
        """gap is the number of steps between the starts of the two bursts.

        The first burst starts at a random step of the onset_window that follows the lead-in.
        """
        super().__init__(in_size=2 * channels_per_group, out_size=2)
        if gap < burst_steps:
            raise ValueError("gap must be at least burst_steps, so that bursts do not overlap")
        self.gap = gap
        self.lead_steps = lead_steps
        self.channels_per_group = channels_per_group
        self.burst_steps = burst_steps
        self.burst_probability = burst_probability
        self.background_probability = background_probability
        self.onset_window = onset_window
        self.num_steps = lead_steps + onset_window + gap + burst_steps + tail_steps

    def sample(self, num_trials: int, generator: torch.Generator) -> Batch:
        labels = torch.randint(2, (num_trials,), generator=generator)
        jitter = torch.randint(self.onset_window, (num_trials,), generator=generator)
        onset = self.lead_steps + jitter
        start_a = onset + self.gap * labels
        start_b = onset + self.gap * (1 - labels)

        probability = torch.cat(
            [self._group_probability(start_a), self._group_probability(start_b)], dim=2
        )
        inputs = (torch.rand(probability.shape, generator=generator) < probability).float()
        return Batch(inputs, labels, response_start=self.lead_steps)

    def _group_probability(self, start: torch.Tensor) -> torch.Tensor:
        """Spike probability of one group, shaped (time, batch, channels_per_group)."""
        elapsed = torch.arange(self.num_steps).unsqueeze(1) - start
        in_burst = (elapsed >= 0) & (elapsed < self.burst_steps)
        probability = torch.where(in_burst, self.burst_probability, self.background_probability)
        return probability.unsqueeze(2).expand(-1, -1, self.channels_per_group)
