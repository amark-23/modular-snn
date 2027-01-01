import pytest
import torch

from tasks.memory import SpikeOrderTask


def rng(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_shapes_and_labels():
    task = SpikeOrderTask(gap=10, lead_steps=20)
    batch = task.sample(8, rng())

    assert batch.inputs.shape == (task.num_steps, 8, task.in_size)
    assert set(batch.inputs.unique().tolist()) <= {0.0, 1.0}
    assert set(batch.labels.tolist()) <= {0, 1}


def test_bursts_follow_the_label_and_gap():
    task = SpikeOrderTask(gap=10, lead_steps=20, burst_probability=1.0, background_probability=0.0)
    batch = task.sample(50, rng())
    first_a = batch.inputs[:, :, 0].argmax(dim=0)
    first_b = batch.inputs[:, :, -1].argmax(dim=0)

    expected = torch.where(batch.labels == 0, 10, -10)

    assert torch.equal(first_b - first_a, expected)


def test_every_burst_is_complete():
    task = SpikeOrderTask(gap=10, lead_steps=20, burst_probability=1.0, background_probability=0.0)
    counts = task.sample(200, rng()).inputs.sum(dim=0)

    assert torch.all(counts == task.burst_steps)


def test_no_burst_during_the_lead_in():
    task = SpikeOrderTask(gap=10, lead_steps=20, burst_probability=1.0, background_probability=0.0)

    assert task.sample(200, rng()).inputs[: task.lead_steps].sum() == 0


def test_same_seed_gives_same_trials():
    task = SpikeOrderTask(gap=10, lead_steps=20)

    assert torch.equal(task.sample(5, rng(3)).inputs, task.sample(5, rng(3)).inputs)


def test_rejects_overlapping_bursts():
    with pytest.raises(ValueError):
        SpikeOrderTask(gap=2, lead_steps=0, burst_steps=3)
