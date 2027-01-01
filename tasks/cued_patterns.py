from dataclasses import dataclass

import torch
from torch import Tensor

from tasks.base import Batch, Task
from tasks.bursts import draw_spikes, in_burst, random_starts
from tasks.rules import TWO_BACK
from tasks.value_stream import NOT_SCORED


@dataclass(frozen=True)
class CuedStreams:
    """Streams of patterns in blocks. Every block begins with a cue that names its rule."""

    patterns: Tensor  # (batch, patterns, groups)
    rules: Tensor  # (batch, blocks)
    cue_starts: Tensor  # (batch, blocks)
    pattern_starts: Tensor  # (batch, patterns)
    answers: Tensor  # (batch, patterns): 1 for different, 0 for quiet, or NOT_SCORED


class CuedPatternTask(Task):
    """Is each pattern different from the one before, or from two before? A cue tells which.

    The rule alternates from block to block. The output must fire within the
    answer_steps that begin with a pattern if it is different, and stay quiet if it is
    the same or if there is nothing to compare with.

    The first pattern after a change from one back to two back is NOT_SCORED. Under
    the one-back rule only the last pattern needs to be kept, so the one before it may
    be gone.

    The input is [value of the cue, signal of the cue, groups, signal of a pattern].
    The value bursts for the two-back rule. A different pattern differs in one group.
    """

    def __init__(
        self,
        num_groups: int,
        num_blocks: int,
        patterns_per_block: int,
        gap_range: tuple[int, int],
        answer_steps: int,
        lead_steps: int = 30,
        lead_jitter: int = 20,
        channels_per_group: int = 8,
        burst_steps: int = 5,
        burst_probability: float = 0.5,
        background_probability: float = 0.02,
    ) -> None:
        """gap_range bounds the steps from one cue or pattern to the next."""
        super().__init__(in_size=(num_groups + 3) * channels_per_group, out_size=1)
        if patterns_per_block < 2:
            raise ValueError("patterns_per_block must be at least 2")
        if not max(answer_steps, burst_steps) <= gap_range[0] <= gap_range[1]:
            raise ValueError("gaps must be at least answer_steps, and the shortest comes first")
        self.num_groups = num_groups
        self.num_blocks = num_blocks
        self.patterns_per_block = patterns_per_block
        self.gap_range = gap_range
        self.answer_steps = answer_steps
        self.lead_steps = lead_steps
        self.lead_jitter = lead_jitter
        self.channels_per_group = channels_per_group
        self.burst_steps = burst_steps
        self.burst_probability = burst_probability
        self.background_probability = background_probability

    @property
    def num_steps(self) -> int:
        events = self.num_blocks * (self.patterns_per_block + 1)
        return self.lead_steps + self.lead_jitter + events * self.gap_range[1]

    def sample(self, num_trials: int, generator: torch.Generator) -> Batch:
        return self.build(self.draw(num_trials, generator), generator)

    def draw(self, num_trials: int, generator: torch.Generator) -> CuedStreams:
        """Random streams in which each pattern is the same or different with equal chances."""
        first_rule = torch.randint(2, (num_trials, 1), generator=generator)
        rules = (first_rule + torch.arange(self.num_blocks)) % 2
        back = 1 + (rules == TWO_BACK).long().repeat_interleave(self.patterns_per_block, dim=1)

        num_patterns = back.shape[1]
        shape = (num_trials, num_patterns)
        patterns = torch.randint(2, (*shape, self.num_groups), generator=generator).bool()
        change = torch.rand(shape, generator=generator) < 0.5
        changed_group = torch.randint(self.num_groups, shape, generator=generator)
        flips = torch.nn.functional.one_hot(changed_group, self.num_groups).bool()
        flips &= change.unsqueeze(2)
        trials = torch.arange(num_trials)
        for index in range(1, num_patterns):
            comparable = (index >= back[:, index]).unsqueeze(1)
            earlier = patterns[trials, (index - back[:, index]).clamp(min=0)]
            patterns[:, index] = torch.where(
                comparable, earlier ^ flips[:, index], patterns[:, index]
            )

        events = random_starts(
            num_trials,
            self.num_blocks * (self.patterns_per_block + 1),
            self.gap_range,
            self.lead_steps,
            self.lead_jitter,
            generator,
        ).reshape(num_trials, self.num_blocks, self.patterns_per_block + 1)
        return CuedStreams(
            patterns=patterns,
            rules=rules,
            cue_starts=events[:, :, 0],
            pattern_starts=events[:, :, 1:].flatten(start_dim=1),
            answers=self.answers(patterns, rules),
        )

    def answers(self, patterns: Tensor, rules: Tensor) -> Tensor:
        """The correct answer to each pattern, (batch, patterns)."""
        by_pattern = rules.repeat_interleave(self.patterns_per_block, dim=1)
        answers = torch.zeros(by_pattern.shape)
        for back, rule in ((1, 1 - TWO_BACK), (2, TWO_BACK)):
            different = torch.zeros(by_pattern.shape)
            different[:, back:] = (patterns[:, back:] != patterns[:, :-back]).any(dim=2).float()
            answers = torch.where(by_pattern == rule, different, answers)
        first_of_block = torch.arange(by_pattern.shape[1]) % self.patterns_per_block == 0
        first_of_block[0] = False  # nothing came before it, so it must stay quiet
        answers[first_of_block & (by_pattern == TWO_BACK)] = NOT_SCORED
        return answers

    def build(self, streams: CuedStreams, generator: torch.Generator) -> Batch:
        steps = torch.arange(self.num_steps).reshape(-1, 1, 1)
        cue = in_burst(steps - streams.cue_starts, self.burst_steps)
        arriving = in_burst(steps - streams.pattern_starts, self.burst_steps)
        groups = (arriving.unsqueeze(3) & streams.patterns).any(dim=2)
        bursting = [
            (cue & (streams.rules == TWO_BACK)).any(dim=2, keepdim=True),
            cue.any(dim=2, keepdim=True),
            groups,
            arriving.any(dim=2, keepdim=True),
        ]
        inputs = draw_spikes(
            torch.cat(bursting, dim=2),
            self.channels_per_group,
            self.burst_probability,
            self.background_probability,
            generator,
        )
        labels = torch.full((self.num_steps, len(streams.patterns), 1), NOT_SCORED)
        trials = torch.arange(len(streams.patterns)).unsqueeze(1).expand_as(streams.answers)
        labels[streams.pattern_starts + self.answer_steps - 1, trials, 0] = streams.answers
        return Batch(inputs, labels)
