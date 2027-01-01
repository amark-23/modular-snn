"""The store-and-recall task with this experiment's settings."""

import torch

from tasks.memory import StoreRecallTask, all_patterns


def is_held_out(config: dict) -> torch.Tensor:
    """For each of all_patterns, whether it is kept out of training."""
    held_out = {tuple(int(c) for c in text) for text in config["held_out_patterns"]}
    patterns = [tuple(row) for row in all_patterns(config["groups"]).int().tolist()]
    unknown = held_out - set(patterns)
    if unknown:
        raise SystemExit(f"config.yaml: held_out_patterns do not fit {config['groups']} groups.")
    return torch.tensor([pattern in held_out for pattern in patterns])


def build_task(
    patterns: str, wait_range: tuple[int, int], config: dict, recall_signal: bool = True
) -> StoreRecallTask:
    """patterns is "all", "trained" or "held_out"."""
    everything, held_out = all_patterns(config["groups"]), is_held_out(config)
    chosen = {"all": everything, "trained": everything[~held_out], "held_out": everything[held_out]}
    return StoreRecallTask(
        patterns=chosen[patterns],
        wait_range=wait_range,
        lead_steps=config["lead_steps"],
        recall_signal=recall_signal,
    )
