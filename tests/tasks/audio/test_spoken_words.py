import pytest
import torch

from tasks.audio import SpokenWordTask


def make_task(words_per_batch: int = 3) -> SpokenWordTask:
    words = torch.arange(5).repeat_interleave(4)
    sounds = words[:, None, None].expand(20, 7, 6).to(torch.uint8)
    return SpokenWordTask(sounds, words, digits=8, words_per_batch=words_per_batch)


def test_batch_holds_equally_many_recordings_of_each_word():
    batch = make_task().sample(12, torch.Generator().manual_seed(0))

    _, counts = batch.labels.unique(return_counts=True)
    assert counts.tolist() == [4, 4, 4]
    assert batch.inputs.shape == (7, 12, 6)
    assert batch.response_start == 6


def test_labels_belong_to_their_recordings():
    batch = make_task().sample(12, torch.Generator().manual_seed(0))

    assert torch.equal(batch.inputs[0, :, 0].long(), batch.labels)


def test_rejects_batches_without_pairs():
    with pytest.raises(ValueError):
        make_task().sample(3, torch.Generator())
