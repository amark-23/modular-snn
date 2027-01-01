"""Test the network on streams of patterns. Saves results.csv and stream.npz in data/."""

import csv
from pathlib import Path

import numpy as np
import torch
import yaml
from blocks import build_network, build_unit
from torch.nn.functional import pad

from library import CHANNELS, COLLECTOR_DELAY
from modsnn.central import MatchUnit
from modsnn.core import Component, simulate
from tasks import NOT_SCORED
from tasks.memory import PatternStreamTask
from training import recent_counts

HERE = Path(__file__).parent
DATA = HERE / "data"
TRIALS_AT_ONCE = 100  # keeps memory use low for long streams
SHOWN_STREAM = (True, True, False, False, True, False)
STREAM_GAP = 30
LEAD = 30


def load_unit(config: dict) -> MatchUnit:
    weights, settings = DATA / "comparator.pt", DATA / "settings.yaml"
    if not weights.exists() or not settings.exists():
        raise SystemExit(f"No trained comparator in {DATA}\nRun first: python {HERE / 'train.py'}")
    trained = yaml.safe_load(settings.read_text())
    changed = [
        key
        for key in ("comparator", "answer_steps", "spike_threshold")
        if trained.get(key) != config[key]
    ]
    if changed:
        raise SystemExit(
            f"The comparator was trained with a different {', '.join(changed)}. "
            f"Train again: python {HERE / 'train.py'}"
        )
    unit = build_unit(config)
    unit.comparator.load_state_dict(torch.load(weights))
    return unit.requires_grad_(False)


@torch.no_grad()
def judge(network: Component, task: PatternStreamTask, config: dict) -> dict[str, float]:
    """Share of correct answers for first, repeated and changed patterns."""
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    correct, different = [], []
    for _ in range(config["test_trials"] // TRIALS_AT_ONCE):
        batch = task.sample(TRIALS_AT_ONCE, generator)
        inputs = pad(batch.inputs, (0, 0, 0, 0, 0, COLLECTOR_DELAY))
        spikes = simulate(network, inputs).spikes[COLLECTOR_DELAY:]  # in step with the labels
        counts = recent_counts(spikes, config["answer_steps"])
        by_trial = batch.labels[:, :, 0].T  # one scored step per pattern, in order
        scored = by_trial != NOT_SCORED
        labels = by_trial[scored].reshape(TRIALS_AT_ONCE, -1).bool()
        answers = counts[:, :, 0].T[scored].reshape(TRIALS_AT_ONCE, -1) > config["spike_threshold"]
        correct.append(answers == labels)
        different.append(labels)
    correct, different = torch.cat(correct).float(), torch.cat(different)
    later_correct, later_different = correct[:, 1:], different[:, 1:]
    return {
        "first": correct[:, 0].mean().item(),
        "same": later_correct[~later_different].mean().item(),
        "different": later_correct[later_different].mean().item(),
    }


def test_streams(config: dict) -> list[dict]:
    """Every test is a condition, a number of groups, and how many groups may change."""
    tests = [
        ("intact", groups, (1, None) if groups > 1 else (1,)) for groups in config["test_groups"]
    ]
    tests.append(("partial_reset", max(config["test_groups"]), (None,)))
    tests.append(("loop_cut", config["loop_cut_groups"], (1,)))
    rows = []
    for condition, groups, changes in tests:
        unit = load_unit(config)
        if condition == "loop_cut":
            unit.memory.cut_loop()
        network = build_network(unit, groups, full_reset=condition != "partial_reset")
        for gap in config["test_gaps"]:
            for changed in changes:
                task = PatternStreamTask(
                    num_groups=groups,
                    num_patterns=config["test_patterns_per_trial"],
                    gap_range=(gap, gap),
                    answer_steps=config["answer_steps"],
                    changed_groups=changed,
                    channels_per_group=CHANNELS,
                )
                shares = judge(network, task, config)
                name = "any" if changed is None else str(changed)
                print(
                    f"{condition:13} {groups} groups, gap {gap:3}, {name:>3} changed:  "
                    f"first {100 * shares['first']:5.1f}%  same {100 * shares['same']:5.1f}%  "
                    f"different {100 * shares['different']:5.1f}%",
                    flush=True,
                )
                rows.append(
                    {"condition": condition, "groups": groups, "gap": gap, "changed_groups": name}
                    | shares
                    | {"accuracy": (shares["same"] + shares["different"]) / 2}
                )
    return rows


@torch.no_grad()
def save_stream(config: dict) -> None:
    """Average activity of one unit while it follows one fixed stream."""
    length, trials = len(SHOWN_STREAM), config["test_trials"] // 2
    task = PatternStreamTask(
        1, length, (STREAM_GAP, STREAM_GAP), config["answer_steps"], channels_per_group=CHANNELS
    )
    patterns = torch.tensor(SHOWN_STREAM).reshape(1, -1, 1).expand(trials, -1, 1)
    starts = (LEAD + STREAM_GAP * torch.arange(length)).expand(trials, -1)
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    batch = task.build(patterns, starts, LEAD + STREAM_GAP * length, generator)
    states = simulate(load_unit(config), batch.inputs).states
    parts = {
        "switch": [state.held for state in states],
        "hidden": [state.comparator.spikes["hidden"] for state in states],
        "different": [state.comparator.spikes["different"] for state in states],
    }
    np.savez(
        DATA / "stream.npz",
        values=np.array(SHOWN_STREAM),
        starts=starts[0].numpy(),
        **{name: torch.stack(spikes).mean(dim=1).numpy() for name, spikes in parts.items()},
    )


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    rows = test_streams(config)
    with open(DATA / "results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    save_stream(config)


if __name__ == "__main__":
    main()
