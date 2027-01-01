import pytest
import torch

from tasks import NOT_SCORED
from tasks.memory import PatternStreamTask


def rng() -> torch.Generator:
    return torch.Generator().manual_seed(0)


def noiseless(**settings) -> PatternStreamTask:
    return PatternStreamTask(
        num_groups=4,
        num_patterns=5,
        gap_range=(12, 20),
        answer_steps=12,
        burst_probability=1.0,
        background_probability=0.0,
        channels_per_group=1,
        **settings,
    )


def test_each_pattern_is_scored_once_against_the_previous_one():
    patterns = torch.tensor([[[1, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0]]]).bool()
    starts = torch.tensor([[5, 20, 40]])

    labels = noiseless().build(patterns, starts, num_steps=60, generator=rng()).labels[:, 0, 0]
    scored = (labels != NOT_SCORED).nonzero().flatten()

    assert scored.tolist() == [16, 31, 51]
    assert labels[scored].tolist() == [0, 0, 1]


def test_inputs_show_the_patterns_and_the_signal():
    patterns = torch.tensor([[[1, 0, 0, 1], [0, 1, 0, 0]]]).bool()

    inputs = noiseless().build(patterns, torch.tensor([[5, 20]]), 40, rng()).inputs[:, 0]

    assert inputs[5].tolist() == [1, 0, 0, 1, 1]
    assert inputs[20].tolist() == [0, 1, 0, 0, 1]
    assert inputs[12].sum() == 0


@pytest.mark.parametrize("changed_groups", [1, 3])
def test_patterns_change_in_the_requested_number_of_groups(changed_groups):
    patterns = noiseless(changed_groups=changed_groups)._random_patterns(200, rng())
    distance = (patterns[:, 1:] != patterns[:, :-1]).sum(dim=2)

    assert set(distance.unique().tolist()) == {0, changed_groups}


def test_rejects_gaps_shorter_than_the_answer():
    with pytest.raises(ValueError):
        PatternStreamTask(num_groups=1, num_patterns=2, gap_range=(8, 20), answer_steps=12)


def test_two_back_compares_with_the_pattern_before_the_previous_one():
    patterns = torch.tensor([[[1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]]]).bool()
    starts = torch.tensor([[5, 20, 35, 50]])

    labels = noiseless(back=2).build(patterns, starts, 70, rng()).labels[:, 0, 0]

    assert labels[starts[0] + 11].tolist() == [0, 0, 0, 1]


def test_two_back_patterns_change_from_the_earlier_one():
    patterns = noiseless(changed_groups=1, back=2)._random_patterns(200, rng())
    distance = (patterns[:, 2:] != patterns[:, :-2]).sum(dim=2)

    assert set(distance.unique().tolist()) == {0, 1}
