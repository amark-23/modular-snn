import torch

from tasks import NOT_SCORED
from training import CodeDistanceLoss, HeldValueLoss, PatternLoss, SpikeCountLoss, recent_counts


def test_loss_is_lower_when_the_correct_neuron_spikes_more():
    spikes = torch.zeros(10, 1, 2)
    spikes[:4, 0, 1] = 1.0

    correct = SpikeCountLoss()(spikes, torch.tensor([1]))
    wrong = SpikeCountLoss()(spikes, torch.tensor([0]))

    assert correct < wrong


def test_silence_costs_more_than_guessing():
    labels = torch.tensor([[1.0, 0.0]])
    silent = torch.zeros(10, 1, 2)
    guessing = torch.zeros(10, 1, 2)
    guessing[:3] = 1.0

    loss = PatternLoss(threshold=3.0)

    assert loss(silent, labels) > loss(guessing, labels)


def test_recent_counts_cover_the_last_steps_only():
    spikes = torch.tensor([1.0, 1.0, 0.0, 0.0, 1.0]).reshape(5, 1, 1)

    assert recent_counts(spikes, window=3).flatten().tolist() == [1, 2, 2, 1, 1]


def test_held_value_loss_ignores_steps_that_are_not_scored():
    spikes = torch.zeros(10, 1, 1)
    labels = torch.zeros(10, 1, 1)
    with_gap = labels.clone()
    with_gap[3:6] = NOT_SCORED
    wrong = labels.clone()
    wrong[3:6] = 1.0
    loss = HeldValueLoss(window=3, threshold=1.5)

    assert torch.isclose(loss(spikes, with_gap), loss(spikes, labels))
    assert loss(spikes, wrong) > loss(spikes, labels)


def test_code_loss_wants_same_words_alike_and_other_words_apart():
    loss = CodeDistanceLoss(same_within=1, other_beyond=3, softness=1.0)
    alike, apart = torch.full((1, 2, 8), 9.0), torch.full((1, 2, 8), 9.0)
    apart[0, 1] = -9.0
    same, other = torch.tensor([0, 0]), torch.tensor([0, 1])

    assert loss(alike, same) < 1e-6
    assert loss(apart, other) < 1e-6
    assert loss(apart, same) > 0.1
    assert loss(alike, other) > 0.1


def test_code_loss_dislikes_digits_that_never_change():
    loss = CodeDistanceLoss(same_within=1, other_beyond=3, softness=1.0, balance=1.0)
    changing = torch.full((1, 2, 8), 9.0)
    changing[0, 1] = -9.0
    half_idle = changing.clone()
    half_idle[0, 1, :4] = 9.0
    other = torch.tensor([0, 1])

    assert loss(changing, other) < 1e-6
    assert loss(half_idle, other) > 0.1
