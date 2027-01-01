import torch

from tasks import NOT_SCORED
from tasks.memory import CuedTurnTask


def test_labels_and_inputs_follow_the_events():
    task = CuedTurnTask(
        num_events=3,
        gap_range=(25, 30),
        kept_steps=5,
        settle_steps=20,
        channels_per_group=1,
        burst_probability=1.0,
        background_probability=0.0,
    )
    is_cue = torch.tensor([[True, False, True]])  # cue two back, pattern, cue one back
    rules = torch.tensor([[1, 1, 0]])

    batch = task.build(is_cue, rules, torch.tensor([[30, 60, 90]]), 120, torch.Generator())
    labels = batch.labels[:, 0]

    assert batch.inputs[30, 0].tolist() == [1, 1, 0]
    assert batch.inputs[60, 0].tolist() == [0, 0, 1]
    assert batch.inputs[90, 0].tolist() == [0, 1, 0]
    assert labels[40].tolist() == [1, 0]  # the first cue does not move the turn
    assert labels[64].tolist() == [1, 0]
    assert (labels[65:80] == NOT_SCORED).all()
    assert labels[80].tolist() == [0, 1]
    assert labels[110].tolist() == [1, 0]


def test_samples_have_the_declared_shape():
    task = CuedTurnTask(num_events=4, gap_range=(25, 30), kept_steps=5, settle_steps=20)

    batch = task.sample(6, torch.Generator().manual_seed(0))

    assert batch.inputs.shape == (170, 6, task.in_size)
    assert batch.labels.shape == (170, 6, task.out_size)
