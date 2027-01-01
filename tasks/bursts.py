"""Spikes shared by the tasks in which groups of channels burst over background activity."""

import torch
from torch import Tensor


def in_burst(elapsed: Tensor, burst_steps: int) -> Tensor:
    """Whether a burst that began elapsed steps ago is still going."""
    return (elapsed >= 0) & (elapsed < burst_steps)


def draw_spikes(
    bursting: Tensor,
    channels_per_group: int,
    burst_probability: float,
    background_probability: float,
    generator: torch.Generator,
) -> Tensor:
    """Random spikes, (time, batch, groups * channels_per_group), from (time, batch, groups)."""
    probability = torch.where(
        bursting, burst_probability, background_probability
    ).repeat_interleave(channels_per_group, dim=2)
    return (torch.rand(probability.shape, generator=generator) < probability).float()


def random_starts(
    num_trials: int,
    num_items: int,
    gap_range: tuple[int, int],
    lead_steps: int,
    lead_jitter: int,
    generator: torch.Generator,
) -> Tensor:
    """Steps at which the items of a stream arrive, (batch, items), with random gaps."""
    shape = (num_trials, num_items)
    gaps = torch.randint(gap_range[0], gap_range[1] + 1, shape, generator=generator)
    jitter = torch.randint(lead_jitter + 1, (num_trials, 1), generator=generator)
    return lead_steps + jitter + gaps.cumsum(dim=1) - gaps[:, :1]
