"""Test the trained networks. Saves results.csv, examples.npz and average_activity.npz in data/."""

import csv
from pathlib import Path

import numpy as np
import torch
import yaml
from network import build_network

from modsnn.core import simulate
from modsnn.networks import Network
from tasks import Batch
from tasks.memory import SpikeOrderTask
from training import evaluate

HERE = Path(__file__).parent
DATA = HERE / "data"
STEPS_BEFORE_BURST = 10


def test_trials(gap: int, lead_steps: int, config: dict) -> Batch:
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    task = SpikeOrderTask(gap, lead_steps, tail_steps=config["tail_steps"])
    return task.sample(config["test_trials"], generator)


def require_same_settings(folder: Path, config: dict) -> None:
    """Stop if a network was trained with settings that config.yaml no longer has."""
    path = folder / "settings.yaml"
    trained = yaml.safe_load(path.read_text()) if path.exists() else {}
    changed = [
        key
        for key in ("network", "lead_steps", "tail_steps", "training_gaps", "training")
        if trained.get(key) != config[key]
    ]
    if changed:
        raise SystemExit(
            f"{folder.name} was trained with a different {', '.join(changed)}. "
            f"Train again: python {HERE / 'train.py'}"
        )


def load_network(memory: str, gap: int, config: dict) -> Network:
    task = SpikeOrderTask(gap, config["lead_steps"])
    network = build_network(memory, task.in_size, task.out_size, config["network"])
    path = DATA / f"{memory}_gap{gap}" / "weights.pt"
    if not path.exists():
        raise SystemExit(
            f"No trained network at {path}\n"
            f"Train it first: python {HERE / 'train.py'} --memory {memory}"
        )
    require_same_settings(path.parent, config)
    try:
        network.load_state_dict(torch.load(path))
    except RuntimeError as error:
        raise SystemExit(
            f"{path} does not match the network in config.yaml. Train it again.\n{error}"
        ) from None
    return network


def score(memory: str, trained_gap: int, tested_gap: int, config: dict) -> list[dict]:
    """Accuracy of one network, and of the same network with its loop cut if it has one."""
    network = load_network(memory, trained_gap, config)
    batch = test_trials(tested_gap, config["lead_steps"], config)
    shifted = test_trials(tested_gap, config["longer_lead_steps"], config)

    def row(condition: str) -> dict:
        result = evaluate(network, batch)
        print(
            f"{condition:9} trained on {trained_gap:3}, tested on {tested_gap:3}: "
            f"{100 * result.accuracy:5.1f}%"
        )
        return {
            "condition": condition,
            "trained_gap": trained_gap,
            "tested_gap": tested_gap,
            "accuracy": result.accuracy,
            "accuracy_longer_lead": evaluate(network, shifted).accuracy,
            "spikes_per_trial": result.spikes_per_trial,
        }

    rows = [row(memory)]
    if memory == "loop":
        network.components["memory"].cut_loop()
        rows.append(row("loop_cut"))
    return rows


@torch.no_grad()
def save_examples(gap: int, config: dict) -> None:
    """Memory activity on the first test trial of each class, after the lead-in."""
    batch = test_trials(gap, config["lead_steps"], config)
    picks = [int((batch.labels == label).nonzero()[0]) for label in (0, 1)]
    inputs = batch.inputs[:, picks]
    activity = {"inputs": inputs[batch.response_start :].numpy()}
    for memory in config["memories"]:
        states = simulate(load_network(memory, gap, config), inputs).states
        spikes = torch.stack([state.spikes["memory"] for state in states])
        activity[memory] = spikes[batch.response_start :].numpy()
    np.savez(DATA / "examples.npz", **activity)


@torch.no_grad()
def save_average_activity(gap: int, config: dict) -> None:
    """Chance that each memory neuron spikes at each step, averaged over the trials of each order.

    The first burst starts at the same step in every trial, so that the average stays sharp.
    """
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    task = SpikeOrderTask(
        gap, config["lead_steps"], tail_steps=config["tail_steps"], onset_window=1
    )
    batch = task.sample(config["test_trials"], generator)
    start = batch.response_start - STEPS_BEFORE_BURST
    averages = {}
    for memory in config["memories"]:
        states = simulate(load_network(memory, gap, config), batch.inputs).states
        spikes = torch.stack([state.spikes["memory"] for state in states[start:]])
        by_order = [spikes[:, batch.labels == label].mean(dim=1) for label in (0, 1)]
        averages[memory] = torch.stack(by_order, dim=1).numpy()
    np.savez(DATA / "average_activity.npz", first_burst=STEPS_BEFORE_BURST, gap=gap, **averages)


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    longest = max(config["gaps"])
    pairs = [(gap, gap) for gap in config["gaps"]] + [(longest, config["unseen_gap"])]
    rows = [
        row
        for memory in config["memories"]
        for trained_gap, tested_gap in pairs
        for row in score(memory, trained_gap, tested_gap, config)
    ]
    with open(DATA / "results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    save_examples(longest, config)
    save_average_activity(longest, config)


if __name__ == "__main__":
    main()
