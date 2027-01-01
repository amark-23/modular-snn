import pytest
import torch

from tasks.memory import ONE_BACK, TWO_BACK
from tasks.memory.rules import follow_turns


def turns(events: str) -> list[int]:
    """Events are 1 or 2 for a cue and p for a pattern."""
    rules, rule = [], None
    for event in events:
        rule = {"1": ONE_BACK, "2": TWO_BACK}.get(event, rule)
        rules.append(rule)
    is_cue = torch.tensor([[event != "p" for event in events]])
    return follow_turns(is_cue, torch.tensor([rules])).flatten().tolist()


def test_one_back_keeps_the_turn():
    assert turns("1ppp") == [0, 0, 0, 0, 0]


def test_two_back_alternates():
    assert turns("2ppp") == [0, 0, 1, 0, 1]


def test_change_to_one_back_returns_to_the_memory_with_the_last_pattern():
    # The pattern goes to memory 0, the turn moves to 1, and the cue brings it back.
    assert turns("2p1p") == [0, 0, 1, 0, 0]


def test_change_to_two_back_leaves_the_last_pattern_in_place():
    assert turns("1p2p") == [0, 0, 0, 1, 0]


def test_repeated_cue_changes_nothing():
    assert turns("2p2p") == [0, 0, 1, 1, 0]


def test_rejects_streams_without_a_first_cue():
    with pytest.raises(ValueError):
        follow_turns(torch.tensor([[False, True]]), torch.tensor([[0, 1]]))
