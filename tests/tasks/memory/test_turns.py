import pytest
import torch

from tasks import NOT_SCORED
from tasks.memory import TurnTask


def noiseless(**settings) -> TurnTask:
    defaults = {"num_signals": 2, "gap_range": (20, 30), "kept_steps": 5, "settle_steps": 15}
    return TurnTask(
        **(defaults | settings), channels=1, burst_probability=1.0, background_probability=0.0
    )


def test_every_signal_passes_the_turn():
    starts = torch.tensor([[30, 60]])

    batch = noiseless().build(starts, num_steps=90, generator=torch.Generator())
    labels = batch.labels[:, 0]

    assert batch.inputs[:, 0, 0].nonzero().flatten().tolist() == [*range(30, 35), *range(60, 65)]
    assert labels[34].tolist() == [1, 0]
    assert labels[45].tolist() == [0, 1]
    assert labels[64].tolist() == [0, 1]
    assert labels[75].tolist() == [1, 0]


def test_steps_in_between_are_not_scored():
    labels = noiseless().build(torch.tensor([[30, 60]]), 90, torch.Generator()).labels[:, 0, 0]

    assert (labels[:15] == NOT_SCORED).all()
    assert (labels[35:45] == NOT_SCORED).all()
    assert (labels[15:35] != NOT_SCORED).all()


def test_rejects_signals_closer_than_the_settling_time():
    with pytest.raises(ValueError):
        noiseless(gap_range=(10, 30))


def test_silent_pauses_have_no_background_spikes():
    task = TurnTask(
        num_signals=2, gap_range=(20, 30), kept_steps=5, settle_steps=15, silence_probability=1.0
    )
    starts = torch.tensor([[30, 60]])

    inputs = task.build(starts, 90, torch.Generator().manual_seed(0)).inputs[:, 0].sum(dim=1)
    bursts = [*range(30, 35), *range(60, 65)]

    assert inputs[bursts].sum() > 0
    assert inputs.sum() == inputs[bursts].sum()
