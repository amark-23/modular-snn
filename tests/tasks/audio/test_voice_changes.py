import pytest
import torch

from tasks.audio import VoiceChanges


def test_no_change_keeps_the_recordings():
    sounds = torch.randint(0, 5, (3, 20, 10), dtype=torch.uint8)

    changed = VoiceChanges(bands=0, speed=0.0).apply(sounds, torch.Generator())

    assert torch.equal(changed, sounds)


def test_recordings_move_by_at_most_the_largest_shift():
    sounds = torch.zeros(200, 4, 11, dtype=torch.uint8)
    sounds[:, :, 5] = 1

    changed = VoiceChanges(bands=2, speed=0.0).apply(sounds, torch.Generator().manual_seed(0))

    used = changed.sum(dim=(0, 1)).nonzero().flatten().tolist()
    assert used == [3, 4, 5, 6, 7]
    assert (changed.sum(dim=2) == 1).all()


def test_nothing_enters_from_outside_the_recording():
    sounds = torch.ones(200, 10, 6, dtype=torch.uint8)

    changed = VoiceChanges(bands=3, speed=0.5).apply(sounds, torch.Generator().manual_seed(0))

    assert changed.max() == 1
    assert (changed[:, -1] == 0).any()
    assert (changed[:, 0, 0] == 0).any()


def test_rejects_impossible_changes():
    with pytest.raises(ValueError):
        VoiceChanges(bands=1, speed=1.0)
