"""Test the trained memory block. Saves results.csv and activity.npz in data/."""

import csv
from pathlib import Path

import numpy as np
import torch
import yaml
from network import build_memory
from task import build_task, is_held_out

from modsnn.core import simulate
from modsnn.networks import Network
from tasks import Batch
from tasks.memory import all_patterns
from training import evaluate_pattern

HERE = Path(__file__).parent
DATA = HERE / "data"
CONDITIONS = ("intact", "loop_cut", "no_signal")
ACTIVITY_TRIALS = 3200


def sample_trials(
    patterns: str, wait: int, config: dict, num_trials: int, recall_signal: bool = True
) -> Batch:
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    return build_task(patterns, (wait, wait), config, recall_signal).sample(num_trials, generator)


def load_memory(config: dict) -> Network:
    weights, settings = DATA / "weights.pt", DATA / "settings.yaml"
    if not weights.exists() or not settings.exists():
        raise SystemExit(f"No trained memory in {DATA}\nRun first: python {HERE / 'train.py'}")
    trained = yaml.safe_load(settings.read_text())
    changed = [
        key
        for key in ("groups", "held_out_patterns", "network", "lead_steps", "spike_threshold")
        if trained.get(key) != config[key]
    ]
    if changed:
        raise SystemExit(
            f"The memory was trained with a different {', '.join(changed)}. "
            f"Train again: python {HERE / 'train.py'}"
        )
    wait = config["test_waits"][0]
    task = build_task("all", (wait, wait), config)
    memory = build_memory(task.in_size, task.out_size, config["network"])
    memory.load_state_dict(torch.load(weights))
    return memory


def score(condition: str, patterns: str, wait: int, config: dict) -> dict:
    memory = load_memory(config)
    if condition == "loop_cut":
        memory.components["store"].cut_loop()
    batch = sample_trials(
        patterns, wait, config, config["test_trials"], recall_signal=condition != "no_signal"
    )
    result = evaluate_pattern(memory, batch, config["spike_threshold"])
    print(
        f"{condition:9} {patterns:8} wait {wait:3}:  "
        f"whole pattern {100 * result.pattern_accuracy:5.1f}%  "
        f"single groups {100 * result.output_accuracy:5.1f}%"
    )
    return {
        "condition": condition,
        "patterns": patterns,
        "wait": wait,
        "pattern_accuracy": result.pattern_accuracy,
        "output_accuracy": result.output_accuracy,
        "spikes_per_trial": result.spikes_per_trial,
        "early_rate": result.early_rate,
    }


@torch.no_grad()
def save_activity(wait: int, config: dict) -> None:
    """For each pattern: how often each output answers on, and how active each neuron is."""
    memory = load_memory(config)
    batch = sample_trials("all", wait, config, ACTIVITY_TRIALS)
    recording = simulate(memory, batch.inputs)
    answers = recording.spikes[batch.response_start :].sum(dim=0) > config["spike_threshold"]
    late_wait = slice(batch.response_start - wait // 2, batch.response_start)
    held = torch.stack([state.spikes["store"] for state in recording.states[late_wait]])
    rates = held.mean(dim=0)

    patterns = all_patterns(config["groups"])
    of_pattern = [(batch.labels == pattern).all(dim=1) for pattern in patterns]
    np.savez(
        DATA / "activity.npz",
        wait=wait,
        patterns=patterns.numpy(),
        held_out=is_held_out(config).numpy(),
        answers=torch.stack([answers[own].float().mean(dim=0) for own in of_pattern]).numpy(),
        memory=torch.stack([rates[own].mean(dim=0) for own in of_pattern]).numpy(),
    )


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    rows = [
        score(condition, patterns, wait, config)
        for condition in CONDITIONS
        for patterns in ("trained", "held_out")
        for wait in config["test_waits"]
    ]
    with open(DATA / "results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    save_activity(max(config["longest_waits"]), config)


if __name__ == "__main__":
    main()
