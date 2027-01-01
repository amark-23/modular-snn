from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from modsnn.core import Component
from modsnn.networks.match_unit import MatchState, MatchUnit


@dataclass(frozen=True)
class CuedSelectorState:
    """State of both blocks, and the unit's output that reaches the turn-taker next."""

    rule: MatchState
    turns: Any
    changed: Tensor


class CuedSelector(Component):
    """A turn-taker that alternates under one rule and stays in place under another.

    A match unit reads the cues. Its memory holds the rule, and its comparator spikes
    when a cue differs from the one before. Two things can then move the turn:

    - the signal, which passes only while the first output of the memory fires
    - a change of rule, whose spikes go to change_wires wires of the turn-taker

    The input is [channels of the match unit, signal of the turn-taker].
    """

    def __init__(self, rule: MatchUnit, turns: Component, change_wires: int) -> None:
        if not 1 <= change_wires <= turns.in_size:
            raise ValueError("change_wires must be between 1 and the turn-taker's in_size")
        super().__init__(in_size=rule.in_size + turns.in_size, out_size=turns.out_size)
        self.rule = rule
        self.turns = turns
        self.change_wires = change_wires

    def initial_state(self, batch_size: int) -> CuedSelectorState:
        reference = next(self.parameters())
        return CuedSelectorState(
            rule=self.rule.initial_state(batch_size),
            turns=self.turns.initial_state(batch_size),
            changed=reference.new_zeros(batch_size, self.rule.out_size),
        )

    def forward(self, inputs: Tensor, state: CuedSelectorState) -> tuple[Tensor, CuedSelectorState]:
        cue, signal = inputs[:, : self.rule.in_size], inputs[:, self.rule.in_size :]
        passed = signal * state.rule.held[:, :1]
        pulse = state.changed.amax(dim=1, keepdim=True).expand(-1, self.change_wires)
        heard = torch.cat(
            [
                torch.maximum(passed[:, : self.change_wires], pulse),
                passed[:, self.change_wires :],
            ],
            dim=1,
        )
        spikes, turns = self.turns(heard, state.turns)
        changed, rule = self.rule(cue, state.rule)
        return spikes, CuedSelectorState(rule, turns, changed)
