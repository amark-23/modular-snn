"""The recordings, as tensors, and their division by voice."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from datasets import load_spoken_digits


@dataclass(frozen=True)
class Sounds:
    spikes: Tensor  # (recordings, steps, bands)
    words: Tensor
    voices: Tensor
    names: list[str]  # of the words

    def only(self, voices: list[int]) -> "Sounds":
        """The recordings of these voices."""
        chosen = torch.isin(self.voices, torch.tensor(voices))
        if not chosen.any():
            raise SystemExit(f"There are no recordings of the voices {voices}.")
        return Sounds(self.spikes[chosen], self.words[chosen], self.voices[chosen], self.names)

    def voice_numbers(self) -> list[int]:
        return self.voices.unique().tolist()


def load_sounds(part: str, steps: int) -> Sounds:
    data = load_spoken_digits(part)
    return Sounds(
        spikes=torch.from_numpy(np.ascontiguousarray(data.spikes[:, :steps])),
        words=torch.from_numpy(data.labels).long(),
        voices=torch.from_numpy(data.speakers).long(),
        names=data.words,
    )


def split_training(steps: int, validation_voices: list[int]) -> tuple[Sounds, Sounds]:
    """The training recordings without and with only the validation voices."""
    sounds = load_sounds("train", steps)
    rest = [voice for voice in sounds.voice_numbers() if voice not in validation_voices]
    return sounds.only(rest), sounds.only(validation_voices)
