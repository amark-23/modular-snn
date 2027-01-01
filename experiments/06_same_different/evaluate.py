"""Test both networks. Saves results.csv and activity.npz in data/."""

import csv
from pathlib import Path

import numpy as np
import torch
import yaml
from blocks import build_modular, build_ordinary, build_unit
from task import RoutedTask, build_task

from modsnn.central import MatchUnit
from modsnn.core import Component, simulate
from tasks import Task
from tasks.memory import SameDifferentTask

HERE = Path(__file__).parent
DATA = HERE / "data"
TRIALS_AT_ONCE = 250  # keeps memory use low for large networks
ACTIVITY_TRIALS = 2000
STEPS_BEFORE_SIGNAL = 15
CASES = ((0, 0), (1, 1), (1, 0), (0, 1))  # (first, second) pattern of one group


def load_weights(name: str, keys: tuple[str, ...], config: dict) -> dict | None:
    """Weights of a trained network, or None if it has not been trained."""
    folder = DATA / name
    if not (folder / "weights.pt").exists() or not (folder / "settings.yaml").exists():
        return None
    trained = yaml.safe_load((folder / "settings.yaml").read_text())
    changed = [key for key in keys if trained.get(key) != config[key]]
    if changed:
        raise SystemExit(
            f"The {name} network was trained with a different {', '.join(changed)}. "
            f"Train again: python {HERE / 'train.py'} --network {name}"
        )
    return torch.load(folder / "weights.pt")


def load_unit(config: dict) -> MatchUnit:
    weights = load_weights("modular", ("comparator", "lead_steps", "spike_threshold"), config)
    if weights is None:
        raise SystemExit(f"No trained comparator in {DATA}\nRun first: python {HERE / 'train.py'}")
    unit = build_unit(config)
    unit.comparator.load_state_dict(weights)
    return unit.requires_grad_(False)


@torch.no_grad()
def share_correct(network: Component, task: Task, config: dict) -> tuple[float, float]:
    """Share of correct answers among the trials with equal and with different patterns."""
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    correct, different = [], []
    for _ in range(config["test_trials"] // TRIALS_AT_ONCE):
        batch = task.sample(TRIALS_AT_ONCE, generator)
        counts = simulate(network, batch.inputs).spikes[batch.response_start :].sum(dim=0)
        correct.append((counts > config["spike_threshold"]) == batch.labels.bool())
        different.append(batch.labels.bool())
    correct, different = torch.cat(correct), torch.cat(different)
    return (
        correct[~different].float().mean().item(),
        correct[different].float().mean().item(),
    )


def describe(
    network: str, groups: int, wait: int, changed: int | None, first: str, shares: tuple
) -> dict:
    same, different = shares
    changed_name = "any" if changed is None else str(changed)
    print(
        f"{network:10} {groups} groups, wait {wait:3}, {first:8} first patterns, "
        f"{changed_name:>3} changed:  same {100 * same:5.1f}%  different {100 * different:5.1f}%",
        flush=True,
    )
    return {
        "network": network,
        "groups": groups,
        "wait": wait,
        "changed_groups": changed_name,
        "first_patterns": first,
        "accuracy_same": same,
        "accuracy_different": different,
        "accuracy": (same + different) / 2,
    }


def single_change_task(first: str, wait: int, config: dict) -> SameDifferentTask:
    """Trials for the comparison of both networks, in which at most one group changes.

    When the first pattern is a trained one, so is the second.
    """
    second = "trained" if first == "trained" else "all"
    groups = config["ordinary"]["groups"]
    return build_task(groups, (wait, wait), config, first, second, changed_groups=1)


def test_modular(config: dict) -> list[dict]:
    rows = []
    for groups in config["test_groups"]:
        network = build_modular(load_unit(config), groups, config)
        for wait in config["test_waits"]:
            for changed in (1, None) if groups > 1 else (1,):
                task = RoutedTask(build_task(groups, (wait, wait), config, changed_groups=changed))
                shares = share_correct(network, task, config)
                rows.append(describe("modular", groups, wait, changed, "all", shares))

    groups = config["ordinary"]["groups"]
    for name, first in (("modular", "trained"), ("modular", "held_out"), ("loop_cut", "all")):
        unit = load_unit(config)
        if name == "loop_cut":
            unit.memory.cut_loop()
        network = build_modular(unit, groups, config)
        for wait in config["test_waits"]:
            task = single_change_task(first, wait, config)
            shares = share_correct(network, RoutedTask(task), config)
            rows.append(describe(name, groups, wait, 1, first, shares))
    return rows


def test_ordinary(config: dict) -> list[dict]:
    weights = load_weights("ordinary", ("ordinary", "lead_steps", "spike_threshold"), config)
    if weights is None:
        print("The ordinary network has not been trained, so it is skipped.")
        return []
    network = build_ordinary(config)
    network.load_state_dict(weights)
    groups, rows = config["ordinary"]["groups"], []
    for first in ("trained", "held_out"):
        for wait in config["test_waits"]:
            task = single_change_task(first, wait, config)
            shares = share_correct(network, task, config)
            rows.append(describe("ordinary", groups, wait, 1, first, shares))
    return rows


@torch.no_grad()
def save_activity(config: dict) -> None:
    """Average activity of one unit around the compare signal, for each of the four cases."""
    unit = load_unit(config)
    wait = config["comparator_training"]["longest_wait"]
    task = build_task(1, (wait, wait), config)
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    batch = RoutedTask(task).sample(ACTIVITY_TRIALS, generator)
    states = simulate(unit, batch.inputs).states[batch.response_start - STEPS_BEFORE_SIGNAL :]
    recorded = {
        "switch": torch.stack([state.held for state in states]),
        "hidden": torch.stack([state.comparator.spikes["hidden"] for state in states]),
        "different": torch.stack([state.comparator.spikes["different"] for state in states]),
    }
    first_start = batch.response_start - wait - task.burst_steps
    wires = batch.inputs[first_start : first_start + task.burst_steps, :, : task.channels_per_group]
    first = wires.sum(dim=(0, 2)) > task.burst_steps * task.channels_per_group / 4
    second = first ^ batch.labels[:, 0].bool()
    of_case = [(first == bool(a)) & (second == bool(b)) for a, b in CASES]
    np.savez(
        DATA / "activity.npz",
        signal_step=STEPS_BEFORE_SIGNAL,
        cases=np.array(CASES),
        **{
            name: torch.stack([spikes[:, own].mean(dim=1) for own in of_case], dim=1).numpy()
            for name, spikes in recorded.items()
        },
    )


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    rows = test_modular(config) + test_ordinary(config)
    with open(DATA / "results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    save_activity(config)


if __name__ == "__main__":
    main()
