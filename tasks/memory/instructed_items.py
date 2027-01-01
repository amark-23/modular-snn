from collections.abc import Sequence

import torch
from torch import Tensor

from tasks.bursts import draw_spikes, random_starts
from tasks.memory.instructed_patterns import (
    InstructedPatternTask,
    InstructedStreams,
    Instruction,
)


class InstructedItemTask(InstructedPatternTask):
    """Store, hold and recall for items that a peripheral turns into codes.

    As in InstructedPatternTask, except that a pattern is the number of an item. In the
    streams, patterns is (batch, patterns, 1) and holds these numbers.

    The input is [value of hold, value of recall, signal of the cue, one channel per
    item]. An item arrives as a single spike.
    """

    def __init__(
        self,
        num_items: int,
        blocks: Sequence[tuple[Instruction, int]],
        gap_range: tuple[int, int],
        answer_steps: int,
        **settings,
    ) -> None:
        """settings are those of InstructedPatternTask that concern timing and the cue."""
        super().__init__(1, blocks, gap_range, answer_steps, **settings)
        if num_items < 2:
            raise ValueError("there must be at least 2 items")
        self.num_items = num_items

    def draw(self, num_trials: int, generator: torch.Generator) -> InstructedStreams:
        """Random streams in which each item is the same or different with equal chances."""
        kept = torch.randint(self.num_items, (num_trials,), generator=generator)
        items = []
        for kind in self.pattern_kinds():
            change = torch.rand(num_trials, generator=generator) < 0.5
            shift = torch.randint(1, self.num_items, (num_trials,), generator=generator)
            items.append((kept + shift * change) % self.num_items)
            if kind is Instruction.STORE:
                kept = items[-1]
        starts = random_starts(
            num_trials,
            self.num_events,
            self.gap_range,
            self.lead_steps,
            self.lead_jitter,
            generator,
        )
        return self.arrange(torch.stack(items, dim=1).unsqueeze(2), starts)

    def build_inputs(self, streams: InstructedStreams, generator: torch.Generator) -> Tensor:
        cues = draw_spikes(
            self.cue_bursts(streams),
            self.channels_per_group,
            self.burst_probability,
            self.background_probability,
            generator,
        )
        items = torch.zeros(self.num_steps, len(streams.patterns), self.num_items)
        trials = torch.arange(len(streams.patterns)).unsqueeze(1).expand_as(streams.pattern_starts)
        items[streams.pattern_starts, trials, streams.patterns.squeeze(2)] = 1.0
        return torch.cat([cues, items], dim=2)
