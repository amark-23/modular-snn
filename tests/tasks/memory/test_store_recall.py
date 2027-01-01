import pytest
import torch

from tasks.memory import StoreRecallTask, all_patterns


def rng(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def noiseless(**settings) -> StoreRecallTask:
    return StoreRecallTask(
        patterns=all_patterns(4),
        lead_steps=20,
        burst_probability=1.0,
        background_probability=0.0,
        **settings,
    )


def test_all_patterns_are_distinct():
    patterns = all_patterns(4)

    assert patterns.shape == (16, 4)
    assert len(patterns.unique(dim=0)) == 16


def test_only_the_groups_in_the_label_burst():
    task = noiseless(wait_range=(5, 20))
    batch = task.sample(100, rng())
    groups = batch.inputs[:, :, : 4 * task.channels_per_group]
    counts = groups.sum(dim=0).reshape(100, 4, task.channels_per_group)

    expected = batch.labels.unsqueeze(2) * task.burst_steps

    assert torch.equal(counts, expected.expand_as(counts))


def test_nothing_about_the_pattern_arrives_in_the_scored_period():
    task = noiseless(wait_range=(0, 20))
    batch = task.sample(100, rng())

    assert batch.inputs[batch.response_start :, :, : 4 * task.channels_per_group].sum() == 0


def test_recall_signal_opens_the_scored_period():
    task = noiseless(wait_range=(5, 20))
    batch = task.sample(10, rng())
    signal = batch.inputs[:, :, 4 * task.channels_per_group :]

    assert signal[: batch.response_start].sum() == 0
    assert torch.all(signal[batch.response_start] == 1)


def test_recall_signal_can_be_left_out():
    task = noiseless(wait_range=(5, 20), recall_signal=False)

    assert task.sample(10, rng()).inputs[:, :, 4 * task.channels_per_group :].sum() == 0


def test_rejects_invalid_waits():
    with pytest.raises(ValueError):
        noiseless(wait_range=(20, 5))
