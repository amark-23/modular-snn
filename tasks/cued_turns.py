import torch
from torch import Tensor
from torch.nn.functional import one_hot

from tasks.base import Batch, Task
from tasks.bursts import draw_spikes, in_burst, random_starts
from tasks.rules import follow_turns
from tasks.value_stream import NOT_SCORED


class CuedTurnTask(Task):
    """Show whose turn it is while cues change the rule for taking turns.

    Events arrive one after another. Each is a cue, which names a rule, or a pattern.
    The first is always a cue, and a cue may repeat the current rule. tasks.rules
    defines how the turn moves.

    The input is [value of the cue, signal of the cue, signal of a pattern], each on
    its own group of channels. The value bursts for the two-back rule.

    Labels are (time, batch, 2). When an event moves the turn, the old turn holds for
    kept_steps and the new one from settle_steps on, NOT_SCORED in between.
    """

    def __init__(
        self,
        num_events: int,
        gap_range: tuple[int, int],
        kept_steps: int,
        settle_steps: int,
        cue_probability: float = 0.3,
        lead_steps: int = 30,
        lead_jitter: int = 20,
        channels_per_group: int = 8,
        burst_steps: int = 5,
        burst_probability: float = 0.5,
        background_probability: float = 0.02,
    ) -> None:
        """gap_range bounds the steps from the start of one event to the start of the next."""
        super().__init__(in_size=3 * channels_per_group, out_size=2)
        if not burst_steps <= kept_steps <= settle_steps <= gap_range[0] <= gap_range[1]:
            raise ValueError(
                "need burst_steps <= kept_steps <= settle_steps <= both gaps, in order"
            )
        self.num_events = num_events
        self.gap_range = gap_range
        self.kept_steps = kept_steps
        self.settle_steps = settle_steps
        self.cue_probability = cue_probability
        self.lead_steps = lead_steps
        self.lead_jitter = lead_jitter
        self.channels_per_group = channels_per_group
        self.burst_steps = burst_steps
        self.burst_probability = burst_probability
        self.background_probability = background_probability

    def sample(self, num_trials: int, generator: torch.Generator) -> Batch:
        return self.build(*self.draw(num_trials, generator), self.num_steps, generator)

    @property
    def num_steps(self) -> int:
        return self.lead_steps + self.lead_jitter + self.num_events * self.gap_range[1]

    def draw(self, num_trials: int, generator: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
        """Random events: is_cue, rules and starts, as build() expects them."""
        shape = (num_trials, self.num_events)
        is_cue = torch.rand(shape, generator=generator) < self.cue_probability
        is_cue[:, 0] = True
        drawn = torch.randint(2, shape, generator=generator)
        latest_cue = (is_cue * torch.arange(self.num_events)).cummax(dim=1).values
        rules = drawn.gather(1, latest_cue)
        starts = random_starts(
            num_trials,
            self.num_events,
            self.gap_range,
            self.lead_steps,
            self.lead_jitter,
            generator,
        )
        return is_cue, rules, starts

    def build(
        self,
        is_cue: Tensor,
        rules: Tensor,
        starts: Tensor,
        num_steps: int,
        generator: torch.Generator,
    ) -> Batch:
        """Make trials from events, all (batch, events). rules holds the rule from each event on."""
        elapsed = torch.arange(num_steps).reshape(-1, 1, 1) - starts  # (time, batch, events)
        arriving = in_burst(elapsed, self.burst_steps)
        groups = [arriving & is_cue & (rules == 1), arriving & is_cue, arriving & ~is_cue]
        inputs = draw_spikes(
            torch.stack([group.any(dim=2) for group in groups], dim=2),
            self.channels_per_group,
            self.burst_probability,
            self.background_probability,
            generator,
        )

        turns = follow_turns(is_cue, rules)
        passed = (elapsed >= self.kept_steps).sum(dim=2)
        labels = one_hot(turns.gather(1, passed.T).T, 2).float()
        moves = turns[:, 1:] != turns[:, :-1]
        moving = (elapsed >= self.kept_steps) & (elapsed < self.settle_steps) & moves
        labels[moving.any(dim=2)] = NOT_SCORED
        labels[: self.settle_steps] = NOT_SCORED
        return Batch(inputs, labels)
