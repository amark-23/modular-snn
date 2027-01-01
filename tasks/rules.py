"""Two rules for comparing patterns, and the turns that two memories must take to follow them.

One back: every pattern goes to the memory that received the last one.
Two back: every pattern goes to the other memory.

A change of rule therefore moves the turn by itself, and a pattern moves it only
under the two-back rule.
"""

import torch
from torch import Tensor

ONE_BACK, TWO_BACK = 0, 1


def follow_turns(is_cue: Tensor, rules: Tensor) -> Tensor:
    """The turn, 0 or 1, before the first event and after each event: (batch, events + 1).

    is_cue and rules are (batch, events). rules holds the rule that applies from the
    event on. The first event must be a cue. It sets the rule and does not move the turn.
    """
    if not is_cue[:, 0].all():
        raise ValueError("every stream must begin with a cue")
    previous = torch.cat([rules[:, :1], rules[:, :-1]], dim=1)
    moves = torch.where(is_cue, rules != previous, rules == TWO_BACK)
    turns = moves.cumsum(dim=1) % 2
    return torch.cat([torch.zeros_like(turns[:, :1]), turns], dim=1)
