import torch
from torch import Tensor

from tasks.base import Batch, Task
from tasks.bursts import draw_spikes, in_burst, random_starts
from tasks.value_stream import NOT_SCORED


class PatternStreamTask(Task):
    """Patterns keep arriving. Is each one different from the one that came `back` patterns ago?

    A signal marks each pattern. The output must fire within the answer_steps that
    begin with a pattern if it differs from the earlier one, and stay quiet if it is
    the same. It must also stay quiet at the first `back` patterns.

    Labels are (time, batch, 1). Each pattern is scored once, at the last of its
    answer_steps, and every other step is NOT_SCORED.
    """

    def __init__(
        self,
        num_groups: int,
        num_patterns: int,
        gap_range: tuple[int, int],
        answer_steps: int,
        changed_groups: int | None = None,
        back: int = 1,
        lead_steps: int = 30,
        lead_jitter: int = 20,
        channels_per_group: int = 8,
        burst_steps: int = 5,
        burst_probability: float = 0.5,
        background_probability: float = 0.02,
    ) -> None:
        """gap_range bounds the steps from the start of one pattern to the start of the next.

        changed_groups sets in how many groups a different pattern differs. None draws
        the number at random. back sets how far back to compare, 1 being the pattern before.
        """
        super().__init__(in_size=(num_groups + 1) * channels_per_group, out_size=1)
        if not max(answer_steps, burst_steps) <= gap_range[0] <= gap_range[1]:
            raise ValueError("gaps must be at least answer_steps, and the shortest comes first")
        if changed_groups is not None and not 1 <= changed_groups <= num_groups:
            raise ValueError("changed_groups must be between 1 and num_groups")
        if not 1 <= back < num_patterns:
            raise ValueError("back must be at least 1 and less than num_patterns")
        self.back = back
        self.num_groups = num_groups
        self.num_patterns = num_patterns
        self.gap_range = gap_range
        self.answer_steps = answer_steps
        self.changed_groups = changed_groups
        self.lead_steps = lead_steps
        self.lead_jitter = lead_jitter
        self.channels_per_group = channels_per_group
        self.burst_steps = burst_steps
        self.burst_probability = burst_probability
        self.background_probability = background_probability

    def sample(self, num_trials: int, generator: torch.Generator) -> Batch:
        patterns = self._random_patterns(num_trials, generator)
        starts = random_starts(
            num_trials,
            self.num_patterns,
            self.gap_range,
            self.lead_steps,
            self.lead_jitter,
            generator,
        )
        num_steps = self.lead_steps + self.lead_jitter + self.num_patterns * self.gap_range[1]
        return self.build(patterns, starts, num_steps, generator)

    def build(
        self, patterns: Tensor, starts: Tensor, num_steps: int, generator: torch.Generator
    ) -> Batch:
        """Make trials from patterns, (batch, patterns, groups), and their starting steps."""
        elapsed = torch.arange(num_steps).reshape(-1, 1, 1) - starts  # (time, batch, patterns)
        arriving = in_burst(elapsed, self.burst_steps)
        groups = (arriving.unsqueeze(3) & patterns).any(dim=2)
        inputs = draw_spikes(
            torch.cat([groups, arriving.any(dim=2, keepdim=True)], dim=2),
            self.channels_per_group,
            self.burst_probability,
            self.background_probability,
            generator,
        )

        different = torch.zeros(patterns.shape[:2], dtype=torch.bool)
        earlier, later = patterns[:, : -self.back], patterns[:, self.back :]
        different[:, self.back :] = (later != earlier).any(dim=2)
        labels = torch.full((num_steps, len(patterns), 1), NOT_SCORED)
        trials = torch.arange(len(patterns)).unsqueeze(1).expand_as(starts)
        labels[starts + self.answer_steps - 1, trials, 0] = different.float()
        return Batch(inputs, labels)

    def _random_patterns(self, num_trials: int, generator: torch.Generator) -> Tensor:
        """Random first patterns, then a change from the earlier one with a chance of one half."""
        shape = (num_trials, self.num_patterns, self.num_groups)
        rank = torch.rand(shape, generator=generator).argsort(dim=2).argsort(dim=2)
        if self.changed_groups is None:
            count = torch.randint(1, self.num_groups + 1, (*shape[:2], 1), generator=generator)
        else:
            count = self.changed_groups
        change = torch.rand((*shape[:2], 1), generator=generator) < 0.5
        flips = (rank < count) & change
        first = (num_trials, self.back, self.num_groups)
        flips[:, : self.back] = torch.randint(2, first, generator=generator).bool()
        patterns = torch.empty_like(flips)
        for offset in range(self.back):
            patterns[:, offset :: self.back] = flips[:, offset :: self.back].cumsum(dim=1) % 2 == 1
        return patterns
