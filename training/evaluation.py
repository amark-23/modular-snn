from collections.abc import Callable
from dataclasses import dataclass

import torch

from modsnn.core import Component, simulate
from tasks import NOT_SCORED, Batch
from training.losses import recent_counts

# Gives the accuracy, and a number of spikes to spot a silent network
Scorer = Callable[[Component, Batch], tuple[float, float]]


@dataclass(frozen=True)
class Evaluation:
    accuracy: float
    spikes_per_trial: float  # summed over output neurons; near 0 means a silent network


@dataclass(frozen=True)
class PatternEvaluation:
    pattern_accuracy: float  # share of trials with every output correct
    output_accuracy: float  # share of single outputs that are correct
    spikes_per_trial: float  # summed over output neurons, in the scored period
    early_rate: float  # output spikes per neuron and step before the scored period


@torch.no_grad()
def evaluate(model: Component, batch: Batch) -> Evaluation:
    """Score a model whose answer is the output neuron that spikes the most."""
    counts = simulate(model, batch.inputs).spikes[batch.response_start :].sum(dim=0)
    correct = counts.argmax(dim=1) == batch.labels
    return Evaluation(
        accuracy=correct.float().mean().item(),
        spikes_per_trial=counts.sum(dim=1).mean().item(),
    )


@torch.no_grad()
def evaluate_pattern(model: Component, batch: Batch, threshold: float) -> PatternEvaluation:
    """Score a model in which each output is on if it spikes more often than the threshold."""
    spikes = simulate(model, batch.inputs).spikes
    counts = spikes[batch.response_start :].sum(dim=0)
    correct = (counts > threshold) == batch.labels.bool()
    return PatternEvaluation(
        pattern_accuracy=correct.all(dim=1).float().mean().item(),
        output_accuracy=correct.float().mean().item(),
        spikes_per_trial=counts.sum(dim=1).mean().item(),
        early_rate=spikes[: batch.response_start].mean().item(),
    )


def pattern_scorer(threshold: float) -> Scorer:
    """Scores the share of trials with every output correct."""

    def score(model: Component, batch: Batch) -> tuple[float, float]:
        result = evaluate_pattern(model, batch, threshold)
        return result.pattern_accuracy, result.spikes_per_trial

    return score


def held_value_scorer(window: int, threshold: float) -> Scorer:
    """Scores the share of scored steps at which every output shows the correct value."""

    @torch.no_grad()
    def score(model: Component, batch: Batch) -> tuple[float, float]:
        spikes = simulate(model, batch.inputs).spikes
        shown = recent_counts(spikes, window) > threshold
        scored = batch.labels[:, :, 0] != NOT_SCORED
        correct = (shown == batch.labels.bool()).all(dim=2)
        return correct[scored].float().mean().item(), spikes.sum(dim=(0, 2)).mean().item()

    return score
