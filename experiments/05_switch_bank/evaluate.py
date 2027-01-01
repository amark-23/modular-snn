"""Test banks of copies of the trained switch. Saves results.csv and activity.npz in data/."""

import csv
from pathlib import Path

import numpy as np
import torch
import yaml
from blocks import build_bank, build_switch
from task import build_task

from modsnn.core import simulate
from modsnn.networks import MemoryBlock
from training import evaluate_pattern

HERE = Path(__file__).parent
DATA = HERE / "data"
TRIALS_AT_ONCE = 250  # keeps memory use low for large banks
ACTIVITY_TRIALS = 1000
STEPS_BEFORE_INPUT = 10


def load_switch(config: dict) -> MemoryBlock:
    """The trained switch, frozen."""
    weights, settings = DATA / "switch.pt", DATA / "settings.yaml"
    if not weights.exists() or not settings.exists():
        raise SystemExit(f"No trained switch in {DATA}\nRun first: python {HERE / 'train.py'}")
    trained = yaml.safe_load(settings.read_text())
    changed = [
        key
        for key in ("switch", "lead_steps", "spike_threshold")
        if trained.get(key) != config[key]
    ]
    if changed:
        raise SystemExit(
            f"The switch was trained with a different {', '.join(changed)}. "
            f"Train again: python {HERE / 'train.py'}"
        )
    wait = config["test_waits"][0]
    switch = build_switch(build_task(1, (wait, wait), config), config["switch"])
    switch.load_state_dict(torch.load(weights))
    return switch.requires_grad_(False)


def score(condition: str, copies: int, wait: int, config: dict) -> dict:
    switch = load_switch(config)
    if condition == "loop_cut":
        switch.cut_loop()
    task = build_task(copies, (wait, wait), config)
    bank = build_bank(switch, copies, task)
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    parts = [
        evaluate_pattern(bank, task.sample(TRIALS_AT_ONCE, generator), config["spike_threshold"])
        for _ in range(config["test_trials"] // TRIALS_AT_ONCE)
    ]
    row = {
        "condition": condition,
        "copies": copies,
        "wait": wait,
        "pattern_accuracy": float(np.mean([part.pattern_accuracy for part in parts])),
        "output_accuracy": float(np.mean([part.output_accuracy for part in parts])),
    }
    print(
        f"{condition:8} {copies:2} switches, wait {wait:3}:  "
        f"whole pattern {100 * row['pattern_accuracy']:5.1f}%  "
        f"single groups {100 * row['output_accuracy']:6.2f}%",
        flush=True,
    )
    return row


@torch.no_grad()
def save_activity(wait: int, config: dict) -> None:
    """Chance that each store neuron of one switch spikes at each step, when shown off and on."""
    task = build_task(1, (wait, wait), config)
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    batch = task.sample(ACTIVITY_TRIALS, generator)
    shown = batch.response_start - wait - task.burst_steps
    start = shown - STEPS_BEFORE_INPUT
    states = simulate(load_switch(config), batch.inputs).states
    spikes = torch.stack([state.spikes["store"] for state in states[start:]])
    by_label = [spikes[:, batch.labels[:, 0] == label].mean(dim=1) for label in (0, 1)]
    np.savez(
        DATA / "activity.npz",
        rates=torch.stack(by_label, dim=1).numpy(),
        input_step=STEPS_BEFORE_INPUT,
        recall_step=batch.response_start - start,
    )


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    rows = [
        score("intact", copies, wait, config)
        for copies in config["bank_sizes"]
        for wait in config["test_waits"]
    ]
    rows += [
        score("loop_cut", config["compared_size"], wait, config) for wait in config["test_waits"]
    ]
    with open(DATA / "results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    save_activity(max(config["longest_waits"]), config)


if __name__ == "__main__":
    main()
