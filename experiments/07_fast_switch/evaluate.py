"""Test the trained switch. Saves results.csv, speed.npz and stream.npz in data/."""

import csv
from pathlib import Path

import numpy as np
import torch
import yaml
from blocks import load_old_switch

from library import CHANNELS, build_switch
from modsnn.central import MemoryBlock
from modsnn.core import simulate
from tasks.memory import ValueStreamTask
from training import held_value_scorer, recent_counts

HERE = Path(__file__).parent
DATA = HERE / "data"
SPEED_STEPS = 40  # steps after a value arrives for which its display is followed
SHOWN_STREAM = (True, False, False, True, True, False)
STREAM_GAP = 40
LEAD = 30


def load_switch(config: dict) -> MemoryBlock:
    weights, settings = DATA / "switch.pt", DATA / "settings.yaml"
    if not weights.exists() or not settings.exists():
        raise SystemExit(f"No trained switch in {DATA}\nRun first: python {HERE / 'train.py'}")
    trained = yaml.safe_load(settings.read_text())
    changed = [
        key for key in ("switch", "reading", "settle_steps") if trained.get(key) != config[key]
    ]
    if changed:
        raise SystemExit(
            f"The switch was trained with a different {', '.join(changed)}. "
            f"Train again: python {HERE / 'train.py'}"
        )
    switch = build_switch(config["switch"])
    switch.load_state_dict(torch.load(weights))
    return switch.requires_grad_(False)


def test_rng(config: dict) -> torch.Generator:
    return torch.Generator().manual_seed(config["seeds"]["test_trials"])


def test_streams(config: dict) -> list[dict]:
    """Share of steps with the correct value, for streams with equal gaps."""
    rows, score = [], held_value_scorer(**config["reading"])
    for condition in ("intact", "loop_cut"):
        switch = load_switch(config)
        if condition == "loop_cut":
            switch.cut_loop()
        for gap in config["test_gaps"]:
            task = ValueStreamTask(
                config["test_values_per_trial"], (gap, gap), config["settle_steps"]
            )
            rng, trials = test_rng(config), config["test_trials"] // 4
            accuracy = np.mean([score(switch, task.sample(trials, rng))[0] for _ in range(4)])
            print(f"{condition:8} gap {gap:3}:  correct value shown {100 * accuracy:5.1f}%")
            rows.append({"condition": condition, "gap": gap, "accuracy": float(accuracy)})
    return rows


@torch.no_grad()
def save_speed(config: dict) -> None:
    """How often a new value is shown, by steps since it arrived.

    The new switch is measured on the second of two values, by whether it changes or not,
    and on the first one. The old switch has no store signal and is measured on a first "on".
    """
    task = ValueStreamTask(2, (LEAD, LEAD), config["settle_steps"])
    trials, rng, reading = config["test_trials"], test_rng(config), config["reading"]
    values = torch.randint(2, (trials, 2), generator=rng).bool()
    starts = torch.tensor([LEAD, 2 * LEAD]).expand(trials, 2)
    batch = task.build(values, starts, 2 * LEAD + SPEED_STEPS, rng)
    counts = recent_counts(simulate(load_switch(config), batch.inputs).spikes, reading["window"])
    shown = counts > reading["threshold"]

    def correct_since(start: int, value: torch.Tensor, steps: int) -> torch.Tensor:
        target = torch.stack([value, ~value], dim=1)
        return (shown[start : start + steps] == target).all(dim=2).float()

    first = correct_since(LEAD, values[:, 0], LEAD)
    second = correct_since(2 * LEAD, values[:, 1], SPEED_STEPS)
    changes = values[:, 0] != values[:, 1]
    curves = {
        "first": first.mean(dim=1),
        "changed": second[:, changes].mean(dim=1),
        "unchanged": second[:, ~changes].mean(dim=1),
    }

    old = load_old_switch(config)
    if old is None:
        print("The switch of experiment 05 was not found, so it is left out.")
    else:
        on = torch.ones(trials, 1, dtype=torch.bool)
        single = task.build(on, starts[:, :1], LEAD + SPEED_STEPS, rng)
        quiet = task.build(~on, starts[:, :1] + 10_000, LEAD + SPEED_STEPS, rng)
        inputs = torch.cat([single.inputs[:, :, :CHANNELS], quiet.inputs[:, :, CHANNELS:]], dim=2)
        counts = recent_counts(simulate(old, inputs).spikes, reading["window"])
        curves["old"] = (counts[LEAD:, :, 0] > reading["threshold"]).float().mean(dim=1)
    np.savez(DATA / "speed.npz", **{name: curve.numpy() for name, curve in curves.items()})


@torch.no_grad()
def save_stream(config: dict) -> None:
    """Average activity of every neuron while the switch follows one fixed stream."""
    task = ValueStreamTask(len(SHOWN_STREAM), (STREAM_GAP, STREAM_GAP), config["settle_steps"])
    trials = config["test_trials"] // 4
    values = torch.tensor(SHOWN_STREAM).expand(trials, -1)
    starts = (LEAD + STREAM_GAP * torch.arange(len(SHOWN_STREAM))).expand(trials, -1)
    num_steps = LEAD + STREAM_GAP * len(SHOWN_STREAM)
    batch = task.build(values, starts, num_steps, test_rng(config))
    recording = simulate(load_switch(config), batch.inputs)
    store = torch.stack([state.spikes["store"] for state in recording.states])
    np.savez(
        DATA / "stream.npz",
        store=store.mean(dim=1).numpy(),
        outputs=recording.spikes.mean(dim=1).numpy(),
        values=np.array(SHOWN_STREAM),
        starts=starts[0].numpy(),
    )


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    rows = test_streams(config)
    with open(DATA / "results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    save_speed(config)
    save_stream(config)


if __name__ == "__main__":
    main()
