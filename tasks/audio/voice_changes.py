from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class VoiceChanges:
    """Makes recordings sound like other voices: higher or lower, and slower or faster."""

    bands: int  # largest shift up or down
    speed: float  # largest change of speed, as a share

    def __post_init__(self) -> None:
        if self.bands < 0 or not 0 <= self.speed < 1:
            raise ValueError("bands must not be negative, and speed must be from 0 to below 1")

    def apply(self, sounds: Tensor, generator: torch.Generator) -> Tensor:
        """Change every recording by its own random amount. sounds is (recordings, steps, bands)."""
        count, num_steps, num_bands = sounds.shape
        shift = torch.randint(-self.bands, self.bands + 1, (count, 1), generator=generator)
        speed = 1 + self.speed * (2 * torch.rand(count, 1, generator=generator) - 1)
        steps = (torch.arange(num_steps) * speed).long()  # where each step is read from
        bands = torch.arange(num_bands) - shift
        exists = (steps < num_steps)[:, :, None] & ((bands >= 0) & (bands < num_bands))[:, None]
        steps, bands = steps.clamp(max=num_steps - 1), bands.clamp(0, num_bands - 1)
        recording = torch.arange(count)[:, None, None]
        return sounds[recording, steps[:, :, None], bands[:, None, :]] * exists
