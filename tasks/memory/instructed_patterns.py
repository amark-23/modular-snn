from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import torch
from torch import Tensor
from torch.nn.functional import one_hot

from tasks.base import NOT_SCORED
from tasks.bursts import draw_spikes, in_burst, random_starts


class Instruction(Enum):
    """What to do with the patterns that follow."""

    STORE = "store"  # compare each pattern with the previous one, and keep it
    HOLD = "hold"  # compare each pattern with the last one kept, and keep that one
    RECALL = "recall"  # show the pattern that was kept


@dataclass(frozen=True)
class InstructedStreams:
    patterns: Tensor  # (batch, patterns, groups)
    cue_starts: Tensor  # (batch, blocks)
    pattern_starts: Tensor  # (batch, patterns)
    answers: Tensor  # (batch, patterns): 1 for different, 0 for quiet, or NOT_SCORED
    recalls: Tensor  # (batch, recall blocks, groups): the pattern to show


class InstructedPatternTask:
    """Streams in which brief cues tell a network to store, hold or recall patterns.

    blocks lists each instruction with the number of patterns that follow it, and is
    the same in every trial. A different pattern differs in one group. The first
    pattern to be stored after a hold is NOT_SCORED: the pattern before it was compared
    and not kept.

    The input is [value of hold, value of recall, signal of the cue, groups, signal of a
    pattern]. Hold stays on during a recall.
    """

    def __init__(
        self,
        num_groups: int,
        blocks: Sequence[tuple[Instruction, int]],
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
        if blocks[0][0] is not Instruction.STORE or blocks[0][1] < 1:
            raise ValueError("the first block must store at least one pattern")
        if any(kind is Instruction.RECALL and count for kind, count in blocks):
            raise ValueError("no patterns may arrive during a recall")
        if not max(answer_steps, burst_steps) <= gap_range[0] <= gap_range[1]:
            raise ValueError("gaps must be at least answer_steps, and the shortest comes first")
        self.num_groups = num_groups
        self.blocks = tuple(blocks)
        self.gap_range = gap_range
        self.answer_steps = answer_steps
        self.lead_steps = lead_steps
        self.lead_jitter = lead_jitter
        self.channels_per_group = channels_per_group
        self.burst_steps = burst_steps
        self.burst_probability = burst_probability
        self.background_probability = background_probability

    @property
    def num_events(self) -> int:
        return sum(1 + count for _, count in self.blocks)

    @property
    def num_steps(self) -> int:
        return self.lead_steps + self.lead_jitter + self.num_events * self.gap_range[1]

    def pattern_kinds(self) -> list[Instruction]:
        """The instruction that applies to each pattern."""
        return [kind for kind, count in self.blocks for _ in range(count)]

    def draw(self, num_trials: int, generator: torch.Generator) -> InstructedStreams:
        """Random streams in which each pattern is the same or different with equal chances."""
        kinds = self.pattern_kinds()
        shape = (num_trials, len(kinds))
        changed_group = torch.randint(self.num_groups, shape, generator=generator)
        change = torch.rand(shape, generator=generator) < 0.5
        flips = one_hot(changed_group, self.num_groups).bool() & change.unsqueeze(2)

        kept = torch.randint(2, (num_trials, self.num_groups), generator=generator).bool()
        patterns = []
        for index, kind in enumerate(kinds):
            patterns.append(kept ^ flips[:, index])
            if kind is Instruction.STORE:
                kept = patterns[-1]

        starts = random_starts(
            num_trials,
            self.num_events,
            self.gap_range,
            self.lead_steps,
            self.lead_jitter,
            generator,
        )
        return self.arrange(torch.stack(patterns, dim=1), starts)

    def arrange(self, patterns: Tensor, starts: Tensor) -> InstructedStreams:
        """Streams of given patterns, with starts (batch, events), and their correct answers."""
        cue_events, event = [], 0
        for _, count in self.blocks:
            cue_events.append(event)
            event += 1 + count
        pattern_events = [e for e in range(self.num_events) if e not in cue_events]

        answers, recalls = [], []
        kept, last_was_kept, index = None, True, 0
        for kind, count in self.blocks:
            if kind is Instruction.RECALL:
                recalls.append(kept)
            for _ in range(count):
                pattern = patterns[:, index]
                if kept is None:
                    answer = torch.zeros(len(patterns))
                elif kind is Instruction.STORE and not last_was_kept:
                    answer = torch.full((len(patterns),), NOT_SCORED)
                else:
                    answer = (pattern != kept).any(dim=1).float()
                answers.append(answer)
                last_was_kept = kind is Instruction.STORE
                if last_was_kept:
                    kept = pattern
                index += 1
        none = torch.zeros(len(patterns), 0, self.num_groups, dtype=torch.bool)
        return InstructedStreams(
            patterns=patterns,
            cue_starts=starts[:, cue_events],
            pattern_starts=starts[:, pattern_events],
            answers=torch.stack(answers, dim=1),
            recalls=torch.stack(recalls, dim=1) if recalls else none,
        )

    def cue_bursts(self, streams: InstructedStreams) -> Tensor:
        """Whether hold, recall and the signal of the cue burst: (time, batch, 3)."""
        steps = torch.arange(self.num_steps).reshape(-1, 1, 1)
        cue = in_burst(steps - streams.cue_starts, self.burst_steps)
        hold = torch.tensor([kind is not Instruction.STORE for kind, _ in self.blocks])
        recall = torch.tensor([kind is Instruction.RECALL for kind, _ in self.blocks])
        return torch.stack(
            [(cue & hold).any(dim=2), (cue & recall).any(dim=2), cue.any(dim=2)], dim=2
        )

    def build_inputs(self, streams: InstructedStreams, generator: torch.Generator) -> Tensor:
        """Input spikes, (time, batch, channels)."""
        steps = torch.arange(self.num_steps).reshape(-1, 1, 1)
        arriving = in_burst(steps - streams.pattern_starts, self.burst_steps)
        bursting = [
            self.cue_bursts(streams),
            (arriving.unsqueeze(3) & streams.patterns).any(dim=2),
            arriving.any(dim=2, keepdim=True),
        ]
        return draw_spikes(
            torch.cat(bursting, dim=2),
            self.channels_per_group,
            self.burst_probability,
            self.background_probability,
            generator,
        )
