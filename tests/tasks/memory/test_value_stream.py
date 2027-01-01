import pytest
import torch

from tasks import NOT_SCORED
from tasks.memory import ValueStreamTask


def rng() -> torch.Generator:
    return torch.Generator().manual_seed(0)


def noiseless(**settings) -> ValueStreamTask:
    return ValueStreamTask(
        num_values=2,
        gap_range=(20, 30),
        settle_steps=10,
        burst_probability=1.0,
        background_probability=0.0,
        **settings,
    )


def build_on_then_off():
    values, starts = torch.tensor([[True, False]]), torch.tensor([[5, 30]])
    return noiseless(channels=1).build(values, starts, num_steps=50, generator=rng())


def test_group_bursts_only_for_on_and_signal_for_every_value():
    inputs = build_on_then_off().inputs[:, 0]

    assert inputs[:, 0].nonzero().flatten().tolist() == [5, 6, 7, 8, 9]
    assert inputs[:, 1].nonzero().flatten().tolist() == [5, 6, 7, 8, 9, 30, 31, 32, 33, 34]


def test_labels_follow_the_latest_value():
    labels = build_on_then_off().labels[:, 0]

    assert labels[4].tolist() == [0, 0]
    assert labels[5].tolist() == labels[14].tolist() == [NOT_SCORED, NOT_SCORED]
    assert labels[15].tolist() == labels[29].tolist() == [1, 0]
    assert labels[39].tolist() == [NOT_SCORED, NOT_SCORED]
    assert labels[40].tolist() == [0, 1]


def test_sampled_values_arrive_within_the_trial():
    signal = noiseless().sample(100, rng()).inputs[:, :, 8]

    assert torch.all(signal.sum(dim=0) == 10)


def test_rejects_gaps_shorter_than_the_settling():
    with pytest.raises(ValueError):
        ValueStreamTask(num_values=2, gap_range=(8, 30), settle_steps=10)
