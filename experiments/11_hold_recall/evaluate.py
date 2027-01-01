"""Test the network on streams of store, hold and recall. Nothing is trained.

Saves results.csv, positions.npz and stream.npz in data/.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from blocks import build_network
from torch import Tensor
from torch.nn.functional import pad

from library import CHANNELS, COLLECTOR_DELAY, answer_reading
from modsnn.central import InstructedMemory
from modsnn.core import simulate
from tasks.memory import InstructedPatternTask, InstructedStreams, Instruction
from training import recent_counts

HERE = Path(__file__).parent
DATA = HERE / "data"
TRIALS_AT_ONCE = 100  # keeps memory use low for long streams
STORE, HOLD, RECALL = Instruction.STORE, Instruction.HOLD, Instruction.RECALL
SHOWN_BLOCKS = ((STORE, 3), (HOLD, 4), (RECALL, 0), (STORE, 2), (RECALL, 0))
SHOWN_PATTERNS = ("1010", "1010", "0110", "0110", "0111", "0110", "1110", "0011", "0011")
STREAM_GAP = 30


@dataclass(frozen=True)
class Judgement:
    correct: Tensor  # (trials, patterns): whether each answer is correct
    answers: Tensor  # (trials, patterns): the correct answers, or NOT_SCORED
    digits: Tensor  # (trials, recalls, groups): whether each recalled digit is correct
    leaks: Tensor  # (trials,): whether anything was shown without a request

    def accuracy(self, selected: Tensor) -> float:
        """Average accuracy on the same and on different patterns, among the selected columns."""
        shares = [
            self.correct[:, selected][self.answers[:, selected] == answer].mean()
            for answer in (0, 1)
        ]
        return (sum(shares) / 2).item()


def build_task(groups: int, gap: int, config: dict) -> InstructedPatternTask:
    blocks = [(Instruction(name), count) for name, count in config["blocks"]]
    return InstructedPatternTask(
        num_groups=groups,
        blocks=blocks * config["repeats"],
        gap_range=(gap, gap),
        answer_steps=answer_reading()["answer_steps"],
        channels_per_group=CHANNELS,
    )


def unrequested(task: InstructedPatternTask, streams: InstructedStreams) -> Tensor:
    """Steps outside recalls, (time, trials). A recall ends settle steps after the next cue."""
    settle = task.gap_range[0]
    outside = torch.ones(task.num_steps, len(streams.patterns), dtype=torch.bool)
    steps = torch.arange(task.num_steps).unsqueeze(1)
    for index, (kind, _) in enumerate(task.blocks):
        if kind is RECALL:
            during = steps >= streams.cue_starts[:, index]
            if index + 1 < len(task.blocks):
                during &= steps < streams.cue_starts[:, index + 1] + settle
            outside &= ~during
    return outside


@torch.no_grad()
def judge(network: InstructedMemory, task: InstructedPatternTask, config: dict) -> Judgement:
    threshold = answer_reading()["spike_threshold"]
    reading = config["recall_reading"]
    recall_blocks = [i for i, (kind, _) in enumerate(task.blocks) if kind is RECALL]
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    parts = []
    for _ in range(config["test_trials"] // TRIALS_AT_ONCE):
        streams = task.draw(TRIALS_AT_ONCE, generator)
        inputs = pad(task.build_inputs(streams, generator), (0, 0, 0, 0, 0, COLLECTOR_DELAY))
        spikes = simulate(network, inputs).spikes
        trials = torch.arange(TRIALS_AT_ONCE).unsqueeze(1)

        counts = recent_counts(spikes[COLLECTOR_DELAY:, :, 0], task.answer_steps)
        fired = counts[streams.pattern_starts + task.answer_steps - 1, trials] > threshold

        shown = spikes[:-COLLECTOR_DELAY, :, 1:]
        on = recent_counts(shown, reading["window"]) > reading["threshold"]
        read = streams.cue_starts[:, recall_blocks] + config["recall_read_step"]
        on_off = on[read, trials].unflatten(2, (-1, 2))  # (trials, recalls, groups, 2)
        expected = torch.stack([streams.recalls, ~streams.recalls], dim=3)
        leaks = (shown.any(dim=2) & unrequested(task, streams)).any(dim=0)
        parts.append(
            (
                (fired == (streams.answers == 1)).float(),
                streams.answers,
                (on_off == expected).all(dim=3).float(),
                leaks.float(),
            )
        )
    return Judgement(*(torch.cat(part) for part in zip(*parts, strict=True)))


def test_networks(config: dict) -> tuple[list[dict], dict[str, np.ndarray]]:
    """One row per network and gap, and the accuracy at each position of a hold."""
    controls = config["control_groups"]
    tests = [("instructed", groups) for groups in config["test_groups"]]
    tests.append(("always_store", controls))
    rows, positions = [], {}
    for condition, groups in tests:
        network = build_network(groups, always_store=condition == "always_store")
        for gap in config["test_gaps"]:
            task = build_task(groups, gap, config)
            result = judge(network, task, config)
            kinds = task.pattern_kinds()
            storing = torch.tensor([kind is STORE for kind in kinds])
            storing[0] = False  # nothing came before the first pattern
            holding = torch.tensor([kind is HOLD for kind in kinds])
            row = {
                "store": result.accuracy(storing),
                "hold": result.accuracy(holding),
                "recall_digits": result.digits.mean().item(),
                "recall_patterns": result.digits.all(dim=2).float().mean().item(),
                "leaks": result.leaks.mean().item(),
            }
            text = "  ".join(f"{name} {100 * value:5.1f}%" for name, value in row.items())
            print(f"{condition:12} {groups} groups, gap {gap:2}:  {text}", flush=True)
            rows.append({"condition": condition, "groups": groups, "gap": gap} | row)
            if (groups, gap) == (controls, config["position_gap"]):
                positions[condition] = by_position(result, kinds)
    return rows, positions


def by_position(result: Judgement, kinds: list[Instruction]) -> np.ndarray:
    """Accuracy for the first, second, and later patterns of each hold."""
    numbers, number = [], 0
    for kind in kinds:
        number = number + 1 if kind is HOLD else 0
        numbers.append(number)
    numbers = torch.tensor(numbers)
    last = int(numbers.max())
    return np.array([result.accuracy(numbers == position) for position in range(1, last + 1)])


@torch.no_grad()
def save_stream(config: dict) -> None:
    """Average activity of the network while it follows one fixed stream of four-digit patterns."""
    trials, groups = config["test_trials"] // 5, len(SHOWN_PATTERNS[0])
    task = InstructedPatternTask(
        num_groups=groups,
        blocks=SHOWN_BLOCKS,
        gap_range=(STREAM_GAP, STREAM_GAP),
        answer_steps=answer_reading()["answer_steps"],
        lead_jitter=0,
        channels_per_group=CHANNELS,
    )
    digits = [[digit == "1" for digit in pattern] for pattern in SHOWN_PATTERNS]
    patterns = torch.tensor(digits).expand(trials, -1, -1)
    starts = task.lead_steps + STREAM_GAP * torch.arange(task.num_events)
    streams = task.arrange(patterns, starts.expand(trials, -1))
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    recording = simulate(build_network(groups), task.build_inputs(streams, generator))
    units = torch.stack([state.units.held for state in recording.states])
    mean = recording.spikes.mean(dim=1)
    np.savez(
        DATA / "stream.npz",
        patterns=np.array(SHOWN_PATTERNS),
        instructions=np.array([kind.value for kind, _ in SHOWN_BLOCKS]),
        answers=streams.answers[0].numpy(),
        cue_starts=streams.cue_starts[0].numpy(),
        pattern_starts=streams.pattern_starts[0].numpy(),
        bits=torch.stack([state.bits for state in recording.states]).mean(dim=1).numpy(),
        held=units.reshape(len(units), trials, groups, 2).mean(dim=1).numpy(),
        different=mean[:, :1].numpy(),
        recalled=mean[:, 1:].reshape(len(mean), groups, 2).numpy(),
    )


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    if config["recall_read_step"] >= min(config["test_gaps"]):
        raise SystemExit("recall_read_step must be smaller than every gap in test_gaps.")
    rows, positions = test_networks(config)
    DATA.mkdir(exist_ok=True)
    with open(DATA / "results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez(DATA / "positions.npz", **positions)
    save_stream(config)
    print(f"\nSaved the results in {DATA}")


if __name__ == "__main__":
    main()
