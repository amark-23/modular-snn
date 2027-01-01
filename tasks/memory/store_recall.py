from itertools import product

import torch

from tasks.base import Batch, Task
from tasks.bursts import draw_spikes, in_burst


def all_patterns(num_groups: int) -> torch.Tensor:
    """Every on-off combination of the groups, shaped (2 ** num_groups, num_groups)."""
    return torch.tensor(list(product([0.0, 1.0], repeat=num_groups)))


class StoreRecallTask(Task):
    """Hold a pattern for a random time, and give it back when the recall signal arrives.

    A pattern is a set of input groups that burst together. Each label lists the
    groups that were on, and only the steps from the recall signal onwards count.

    The signal comes at the same step for every trial of a batch and at a different
    step in every batch. The wait varies from trial to trial.
    """

    def __init__(
        self,
        patterns: torch.Tensor,
        wait_range: tuple[int, int],
        lead_steps: int,
        lead_jitter: int = 40,
        response_steps: int = 30,
        channels_per_group: int = 8,
        burst_steps: int = 5,
        burst_probability: float = 0.5,
        background_probability: float = 0.02,
        recall_signal: bool = True,
    ) -> None:
        """patterns is (patterns, groups) with entries 0 or 1. wait_range includes both ends."""
        num_groups = patterns.shape[1]
        super().__init__(in_size=(num_groups + 1) * channels_per_group, out_size=num_groups)
        if not 0 <= wait_range[0] <= wait_range[1]:
            raise ValueError("wait_range must be (shortest, longest) with 0 <= shortest <= longest")
        self.patterns = patterns
        self.wait_range = wait_range
        self.lead_steps = lead_steps
        self.lead_jitter = lead_jitter
        self.response_steps = response_steps
        self.channels_per_group = channels_per_group
        self.burst_steps = burst_steps
        self.burst_probability = burst_probability
        self.background_probability = background_probability
        self.recall_signal = recall_signal

    def sample(self, num_trials: int, generator: torch.Generator) -> Batch:
        choice = torch.randint(len(self.patterns), (num_trials,), generator=generator)
        labels = self.patterns[choice]

        shortest, longest = self.wait_range
        jitter = int(torch.randint(self.lead_jitter + 1, (1,), generator=generator))
        recall_step = self.lead_steps + jitter + self.burst_steps + longest
        waits = torch.randint(shortest, longest + 1, (num_trials,), generator=generator)
        pattern_start = recall_step - waits - self.burst_steps

        steps = torch.arange(recall_step + self.response_steps).unsqueeze(1)
        pattern_shown = in_burst(steps - pattern_start, self.burst_steps).unsqueeze(2)
        signal_shown = in_burst(steps - recall_step, self.burst_steps) & self.recall_signal
        bursting = torch.cat(
            [pattern_shown & labels.bool(), signal_shown.expand(-1, num_trials).unsqueeze(2)],
            dim=2,
        )
        inputs = draw_spikes(
            bursting,
            self.channels_per_group,
            self.burst_probability,
            self.background_probability,
            generator,
        )
        return Batch(inputs, labels, response_start=recall_step)
