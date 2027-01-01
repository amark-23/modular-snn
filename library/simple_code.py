"""A code for sounds that is made by a fixed rule, without learning.

A sound is cut into equal time slices, from its first to its last spike, and into
ranges of bands. Every combination gives one digit: on if this part of the sound is
louder than it is in half of the training recordings.
"""

import numpy as np


def loudness(spikes: np.ndarray, slices: int, ranges: int) -> np.ndarray:
    """Share of each sound's spikes in every slice and range, (recordings, slices * ranges)."""
    parts = np.zeros((len(spikes), slices, ranges))
    bands = np.array_split(np.arange(spikes.shape[2]), ranges)
    for index, sound in enumerate(spikes):
        active = np.flatnonzero(sound.sum(axis=1))
        if len(active) == 0:
            continue
        edges = np.linspace(active[0], active[-1] + 1, slices + 1).round().astype(int)
        for row, (start, end) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            by_band = sound[start:end].sum(axis=0)
            parts[index, row] = [by_band[band].sum() for band in bands]
    total = parts.sum(axis=(1, 2), keepdims=True)
    return (parts / np.maximum(total, 1)).reshape(len(spikes), -1)


class SimpleCode:
    """Learns nothing but the typical loudness of each part."""

    def __init__(self, train_spikes: np.ndarray, slices: int, ranges: int) -> None:
        self.slices = slices
        self.ranges = ranges
        self.typical = np.median(loudness(train_spikes, slices, ranges), axis=0)

    def __call__(self, spikes: np.ndarray) -> np.ndarray:
        """Codes of the sounds, (recordings, digits)."""
        return loudness(spikes, self.slices, self.ranges) > self.typical
