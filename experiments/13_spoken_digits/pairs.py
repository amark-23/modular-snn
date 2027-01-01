"""Pairs of recordings, sorted by whether word and speaker are the same."""

import numpy as np

KINDS = {
    "same_word_same_voice": (True, True),
    "same_word_other_voice": (True, False),
    "other_word_same_voice": (False, True),
    "other_word_other_voice": (False, False),
}


def draw_pairs(
    labels: np.ndarray,
    speakers: np.ndarray,
    same_word: bool,
    same_voice: bool,
    count: int,
    generator: np.random.Generator,
) -> np.ndarray:
    """Random pairs of different recordings, (count, 2)."""
    found, total = [], 0
    while total < count:
        pairs = generator.integers(len(labels), size=(50 * count, 2))
        first, second = pairs.T
        fits = (
            (first != second)
            & ((labels[first] == labels[second]) == same_word)
            & ((speakers[first] == speakers[second]) == same_voice)
        )
        found.append(pairs[fits])
        total += fits.sum()
    return np.concatenate(found)[:count]
