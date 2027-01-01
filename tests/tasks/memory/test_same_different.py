import pytest
import torch

from tasks.memory import SameDifferentTask, all_patterns


def rng(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def shown_patterns(task: SameDifferentTask, num_trials: int = 200):
    batch = task.sample(num_trials, rng())
    groups = task.patterns.shape[1]
    wires = batch.inputs[:, :, : groups * task.channels_per_group]
    wires = wires.reshape(len(wires), num_trials, groups, task.channels_per_group)
    first = wires[: batch.response_start].sum(dim=(0, 3)) > 0
    second = wires[batch.response_start :].sum(dim=(0, 3)) > 0
    return first, second, batch.labels[:, 0].bool()


def noiseless(**settings) -> SameDifferentTask:
    return SameDifferentTask(
        wait_range=(5, 20),
        lead_steps=20,
        burst_probability=1.0,
        background_probability=0.0,
        **settings,
    )


def test_labels_tell_whether_the_patterns_differ():
    first, second, different = shown_patterns(noiseless(patterns=all_patterns(4)))

    assert torch.equal((first != second).any(dim=1), different)
    assert 0 < different.sum() < len(different)


def test_changed_groups_sets_the_distance():
    task = noiseless(patterns=all_patterns(4), changed_groups=1)
    first, second, different = shown_patterns(task)

    assert torch.equal((first != second).sum(dim=1), different.long())


def test_rejects_patterns_without_a_partner():
    with pytest.raises(ValueError, match="no partner"):
        noiseless(patterns=torch.tensor([[0.0, 0.0], [1.0, 1.0]]), changed_groups=1)
