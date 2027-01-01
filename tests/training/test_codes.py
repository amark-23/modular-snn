import torch

from training import best_limit, code_distances, judge_pairs

WORDS = torch.tensor([0, 0, 1, 1])
VOICES = torch.tensor([0, 1, 0, 1])
CODES = torch.tensor(
    [[0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]]
).bool()


def test_distance_is_the_number_of_differing_digits():
    assert code_distances(CODES)[0].tolist() == [0, 1, 5, 6]


def test_pairs_are_judged_by_the_limit():
    distances = code_distances(CODES)

    assert judge_pairs(distances, WORDS, VOICES, limit=3) == (1.0, 1.0)
    assert judge_pairs(distances, WORDS, VOICES, limit=1) == (0.0, 1.0)


def test_best_limit_separates_the_words():
    distances = code_distances(CODES)

    assert judge_pairs(distances, WORDS, VOICES, best_limit(distances, WORDS, VOICES, 6)) == (1, 1)
