"""How well codes tell words apart: same word, similar code; other word, other code."""

import torch
from torch import Tensor

from modsnn.peripherals import Ear
from tasks import Batch
from training.evaluation import Scorer


def code_distances(codes: Tensor) -> Tensor:
    """Number of differing digits for every pair. codes is (recordings, digits), True for on."""
    signs = 2 * codes.float() - 1
    return ((codes.shape[1] - signs @ signs.T) / 2).round().long()


def pair_mask(words: Tensor, voices: Tensor, same_word: bool, same_voice: bool) -> Tensor:
    """Marks the pairs of different recordings of this kind, (recordings, recordings)."""
    word = (words[:, None] == words[None, :]) == same_word
    voice = (voices[:, None] == voices[None, :]) == same_voice
    return word & voice & ~torch.eye(len(words), dtype=torch.bool)


def judge_pairs(
    distances: Tensor, words: Tensor, voices: Tensor, limit: int
) -> tuple[float, float]:
    """Share of same words and of other words judged correctly, for pairs of two voices.

    Two codes count as different if they differ in limit digits or more.
    """
    same = distances[pair_mask(words, voices, same_word=True, same_voice=False)]
    other = distances[pair_mask(words, voices, same_word=False, same_voice=False)]
    if len(same) == 0 or len(other) == 0:
        raise ValueError("there are no pairs of two voices to judge")
    return (same < limit).float().mean().item(), (other >= limit).float().mean().item()


def best_limit(distances: Tensor, words: Tensor, voices: Tensor, digits: int) -> int:
    """The limit with the highest mean of both shares."""
    return max(range(1, digits + 1), key=lambda n: sum(judge_pairs(distances, words, voices, n)))


def code_scorer(voices: Tensor, limit: int) -> Scorer:
    """Scores an ear by the mean share of pairs judged correctly, over same and other words."""

    def score(model: Ear, batch: Batch) -> tuple[float, float]:
        heard = model.hear(batch.inputs)
        shares = judge_pairs(code_distances(heard.codes), batch.labels, voices, limit)
        return sum(shares) / 2, heard.spikes_per_neuron

    return score
