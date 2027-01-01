"""The same-or-different task, and the routing that the modular network needs."""

from dataclasses import replace

import torch
from blocks import CHANNELS

from tasks import Batch, Task
from tasks.memory import SameDifferentTask, all_patterns


class RoutedTask(Task):
    """Sends the first pattern to the switches and the second one to the comparators.

    Each group gets two sets of wires. The set to the switch is open until the compare
    signal, and the set to the comparator from then on. A closed set carries no spikes.
    """

    def __init__(self, task: SameDifferentTask) -> None:
        self.task = task
        self.groups = task.patterns.shape[1]
        super().__init__(in_size=task.in_size + self.groups * CHANNELS, out_size=task.out_size)

    def sample(self, num_trials: int, generator: torch.Generator) -> Batch:
        batch = self.task.sample(num_trials, generator)
        steps, split = len(batch.inputs), self.groups * CHANNELS
        wires = batch.inputs[:, :, :split].reshape(steps, num_trials, self.groups, CHANNELS)
        comparing = (torch.arange(steps) >= batch.response_start).float().reshape(-1, 1, 1, 1)
        routed = torch.cat([wires * (1 - comparing), wires * comparing], dim=3)
        routed = routed.reshape(steps, num_trials, 2 * split)
        return replace(batch, inputs=torch.cat([routed, batch.inputs[:, :, split:]], dim=2))


def is_held_out(config: dict) -> torch.Tensor:
    """For each pattern of the ordinary network, whether it is kept out of its training."""
    settings = config["ordinary"]
    held_out = {tuple(int(c) for c in text) for text in settings["held_out_patterns"]}
    patterns = [tuple(row) for row in all_patterns(settings["groups"]).int().tolist()]
    if held_out - set(patterns):
        raise SystemExit(f"config.yaml: held_out_patterns do not fit {settings['groups']} groups.")
    return torch.tensor([pattern in held_out for pattern in patterns])


def build_task(
    groups: int,
    wait_range: tuple[int, int],
    config: dict,
    first: str = "all",
    second: str = "all",
    changed_groups: int | None = None,
) -> SameDifferentTask:
    """first and second are "all", "trained" or "held_out" patterns of the ordinary network."""

    def select(name: str) -> torch.Tensor:
        patterns = all_patterns(groups)
        if name == "all":
            return patterns
        held_out = is_held_out(config)
        return patterns[held_out if name == "held_out" else ~held_out]

    return SameDifferentTask(
        patterns=select(first),
        partners=select(second),
        wait_range=wait_range,
        lead_steps=config["lead_steps"],
        changed_groups=changed_groups,
        channels_per_group=CHANNELS,
    )
