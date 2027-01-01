"""Test the networks on the two-back task.

Saves results.csv, positions.npz and stream.npz in data/.
"""

import csv
from pathlib import Path

import numpy as np
import torch
import yaml
from blocks import (
    CHANNELS,
    COLLECTOR_DELAY,
    TURNS,
    build_one_back,
    build_turn_taker,
    build_two_back,
    load_unit,
)
from torch import Tensor
from torch.nn.functional import pad

from modsnn.core import Component, simulate
from modsnn.networks import MemoryBlock
from tasks import NOT_SCORED, PatternStreamTask, TurnTask
from tasks.bursts import random_starts
from training import recent_counts

HERE = Path(__file__).parent
DATA = HERE / "data"
TRIALS_AT_ONCE = 100  # keeps memory use low for long streams
SHOWN_STREAM = (True, False, True, False, False, False, True, True)
STREAM_GAP = 30
LEAD, LEAD_JITTER = 30, 20
TURN_TAKER_SETTINGS = ("turn_taker", "kept_steps", "settle_steps")


def load_turn_taker(config: dict) -> MemoryBlock:
    weights, settings = DATA / "turn_taker.pt", DATA / "settings.yaml"
    if not weights.exists() or not settings.exists():
        raise SystemExit(f"No trained turn-taker in {DATA}\nRun first: python {HERE / 'train.py'}")
    trained = yaml.safe_load(settings.read_text())
    changed = [key for key in TURN_TAKER_SETTINGS if trained.get(key) != config[key]]
    if changed:
        raise SystemExit(
            f"The turn-taker was trained with a different {', '.join(changed)}. "
            f"Train again: python {HERE / 'train.py'}"
        )
    turn_taker = build_turn_taker(config)
    turn_taker.load_state_dict(torch.load(weights))
    return turn_taker.requires_grad_(False)


def build_network(condition: str, groups: int, config: dict) -> Component:
    unit = load_unit(config)
    if condition == "one_back":
        return build_one_back(unit, groups, config)
    turn_taker = load_turn_taker(config)
    if condition == "loop_cut":
        turn_taker.cut_loop()
    return build_two_back(unit, turn_taker, groups, config)


def build_task(groups: int, gap: int, answer: dict, config: dict) -> PatternStreamTask:
    return PatternStreamTask(
        num_groups=groups,
        num_patterns=config["test_patterns_per_trial"],
        gap_range=(gap, gap),
        answer_steps=answer["answer_steps"],
        changed_groups=1,
        back=TURNS,
        channels_per_group=CHANNELS,
    )


@torch.no_grad()
def judge(
    network: Component, task: PatternStreamTask, answer: dict, config: dict
) -> tuple[Tensor, Tensor]:
    """Whether each answer is correct, and whether the pattern was different: (trials, patterns)."""
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    correct, different = [], []
    for _ in range(config["test_trials"] // TRIALS_AT_ONCE):
        batch = task.sample(TRIALS_AT_ONCE, generator)
        inputs = pad(batch.inputs, (0, 0, 0, 0, 0, COLLECTOR_DELAY))
        spikes = simulate(network, inputs).spikes[COLLECTOR_DELAY:]  # in step with the labels
        counts = recent_counts(spikes, answer["answer_steps"])
        by_trial = batch.labels[:, :, 0].T  # one scored step per pattern, in order
        scored = by_trial != NOT_SCORED
        labels = by_trial[scored].reshape(TRIALS_AT_ONCE, -1).bool()
        answers = counts[:, :, 0].T[scored].reshape(TRIALS_AT_ONCE, -1) > answer["spike_threshold"]
        correct.append(answers == labels)
        different.append(labels)
    return torch.cat(correct).float(), torch.cat(different)


def test_networks(answer: dict, config: dict) -> tuple[list[dict], np.ndarray]:
    """One row per network and gap, and the accuracy at each position in the stream."""
    controls = config["control_groups"]
    tests = [("two_back", groups) for groups in config["test_groups"]]
    tests += [("one_back", controls), ("loop_cut", controls)]
    rows, positions = [], None
    for condition, groups in tests:
        network = build_network(condition, groups, config)
        for gap in config["test_gaps"]:
            task = build_task(groups, gap, answer, config)
            correct, different = judge(network, task, answer, config)
            later_correct, later_different = correct[:, TURNS:], different[:, TURNS:]
            shares = {
                "first": correct[:, :TURNS].mean().item(),
                "same": later_correct[~later_different].mean().item(),
                "different": later_correct[later_different].mean().item(),
            }
            print(
                f"{condition:8} {groups} groups, gap {gap:3}:  "
                f"first two {100 * shares['first']:5.1f}%  same {100 * shares['same']:5.1f}%  "
                f"different {100 * shares['different']:5.1f}%",
                flush=True,
            )
            rows.append(
                {"condition": condition, "groups": groups, "gap": gap}
                | shares
                | {"accuracy": (shares["same"] + shares["different"]) / 2}
            )
            if (condition, groups, gap) == ("two_back", controls, config["position_gap"]):
                positions = correct.mean(dim=0).numpy()
    return rows, positions


@torch.no_grad()
def correct_turns(config: dict) -> np.ndarray:
    """Share of trials in which only the correct gate is open while each pattern arrives."""
    gap, patterns = config["position_gap"], config["test_patterns_per_trial"]
    trials = config["test_trials"]
    task = TurnTask(
        num_signals=patterns,
        gap_range=(gap, gap),
        kept_steps=config["kept_steps"],
        settle_steps=config["settle_steps"],
        lead_steps=LEAD,
        lead_jitter=LEAD_JITTER,
        channels=CHANNELS,
    )
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    starts = random_starts(trials, patterns, (gap, gap), LEAD, LEAD_JITTER, generator)
    batch = task.build(starts, LEAD + LEAD_JITTER + patterns * gap, generator)
    spikes = simulate(load_turn_taker(config), batch.inputs).spikes

    steps = starts.unsqueeze(0) + torch.arange(task.burst_steps).reshape(-1, 1, 1) - 1
    every_trial = torch.arange(trials).reshape(1, -1, 1).expand_as(steps)
    gates = spikes[steps, every_trial]  # (burst steps, trials, patterns, turns)
    expected = torch.eye(TURNS)[torch.arange(patterns) % TURNS]
    return (gates == expected).all(dim=3).all(dim=0).float().mean(dim=0).numpy()


@torch.no_grad()
def save_stream(answer: dict, config: dict) -> None:
    """Average activity of the network for one group while it follows one fixed stream."""
    length, trials = len(SHOWN_STREAM), config["test_trials"] // 2
    task = PatternStreamTask(
        1,
        length,
        (STREAM_GAP, STREAM_GAP),
        answer["answer_steps"],
        back=TURNS,
        channels_per_group=CHANNELS,
    )
    patterns = torch.tensor(SHOWN_STREAM).reshape(1, -1, 1).expand(trials, -1, 1)
    starts = (LEAD + STREAM_GAP * torch.arange(length)).expand(trials, -1)
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    batch = task.build(patterns, starts, LEAD + STREAM_GAP * length, generator)
    recording = simulate(build_network("two_back", 1, config), batch.inputs)
    routers = [state.components["comparators"] for state in recording.states]
    held = torch.stack([router.copies.held for router in routers])
    np.savez(
        DATA / "stream.npz",
        values=np.array(SHOWN_STREAM),
        starts=starts[0].numpy(),
        turns=torch.stack([router.gates for router in routers]).mean(dim=1).numpy(),
        held=held.reshape(len(held), trials, TURNS, -1).mean(dim=1).numpy(),
        different=recording.spikes.mean(dim=1).numpy(),
    )


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    load_turn_taker(config)
    settings_path = (HERE / config["unit_folder"]).resolve() / "settings.yaml"
    load_unit(config)
    answer = yaml.safe_load(settings_path.read_text())  # the answer is read as in experiment 08
    rows, positions = test_networks(answer, config)
    with open(DATA / "results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez(DATA / "positions.npz", answers=positions, turns=correct_turns(config))
    save_stream(answer, config)


if __name__ == "__main__":
    main()
