"""The store-and-recall task of experiment 04, for any number of groups."""

import torch

from tasks.memory import StoreRecallTask, all_patterns

MOST_GROUPS_TO_LIST = 8
RANDOM_PATTERNS = 10_000


def patterns_for(groups: int, config: dict) -> torch.Tensor:
    """Every pattern if they can be listed, otherwise a random selection."""
    if groups <= MOST_GROUPS_TO_LIST:
        return all_patterns(groups)
    generator = torch.Generator().manual_seed(config["seeds"]["test_patterns"])
    return torch.randint(2, (RANDOM_PATTERNS, groups), generator=generator).float()


def build_task(groups: int, wait_range: tuple[int, int], config: dict) -> StoreRecallTask:
    return StoreRecallTask(
        patterns=patterns_for(groups, config),
        wait_range=wait_range,
        lead_steps=config["lead_steps"],
    )
