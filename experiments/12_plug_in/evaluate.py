"""Plug fake ears into the central system and take them out again. Nothing is trained.

Saves results.csv, tolerance.csv, unplug.csv and stream.npz in data/.
"""

import csv
from pathlib import Path

import numpy as np
import torch
import yaml
from system import ANSWER_DELAY, CUE_CHANNELS, build_body, build_ear, build_port, random_codes
from torch import Tensor
from torch.nn.functional import pad

from library import CHANNELS
from modsnn.core import simulate
from modsnn.ports import Body, BodyState
from tasks.memory import InstructedItemTask, InstructedStreams, Instruction
from training import recent_counts

HERE = Path(__file__).parent
DATA = HERE / "data"
TRIALS_AT_ONCE = 50  # keeps memory use low
STORE, HOLD, RECALL = Instruction.STORE, Instruction.HOLD, Instruction.RECALL
SHOWN_BLOCKS = ((STORE, 2), (HOLD, 2), (RECALL, 0))
SHOWN_WORDS = (0, 1, 2, 1)
UNPLUG_BLOCKS = ((STORE, 2), (HOLD, 0), (RECALL, 0), (HOLD, 1))
SETTLE = 15  # steps after a cue until the instruction is in force


def calibrated_fan_out() -> int:
    path = DATA / "calibration.yaml"
    if not path.exists():
        raise SystemExit(f"Not calibrated yet.\nRun first: python {HERE / 'calibrate.py'}")
    return yaml.safe_load(path.read_text())["fan_out"]


def build_task(blocks, words: int, config: dict, **settings) -> InstructedItemTask:
    return InstructedItemTask(
        num_items=words,
        blocks=blocks,
        gap_range=(config["gap"], config["gap"]),
        answer_steps=config["reading"]["answer_steps"],
        channels_per_group=CHANNELS,
        **settings,
    )


def read_answers(spikes: Tensor, starts: Tensor, config: dict) -> Tensor:
    """Whether the central system reports "different" for each item, (trials, items)."""
    reading = config["reading"]
    counts = recent_counts(spikes[:, :, 0], reading["answer_steps"])
    trials = torch.arange(len(starts)).unsqueeze(1)
    steps = starts + ANSWER_DELAY + reading["answer_steps"] - 1
    return counts[steps, trials] > reading["spike_threshold"]


def read_recalls(spikes: Tensor, starts: Tensor, config: dict) -> tuple[Tensor, Tensor]:
    """On and off of every digit sent after each recall cue, (trials, recalls, digits)."""
    port, steps = build_port(config), config["recall_steps"]
    counts = recent_counts(spikes[:, :, 1:], steps)
    trials = torch.arange(len(starts)).unsqueeze(1)
    active = counts[starts + steps - 1, trials] > config["reading"]["line_threshold"]
    return active[..., port.on], active[..., port.off]


def cue_starts(task: InstructedItemTask, streams: InstructedStreams, kind: Instruction) -> Tensor:
    return streams.cue_starts[:, [i for i, (k, _) in enumerate(task.blocks) if k is kind]]


@torch.no_grad()
def judge(body: Body, codes: Tensor, config: dict) -> dict[str, float]:
    blocks = [(Instruction(name), count) for name, count in config["blocks"]]
    task = build_task(blocks * config["repeats"], config["words"], config)
    kinds = torch.tensor([kind is HOLD for kind in task.pattern_kinds()])
    later = torch.arange(len(kinds)) > 0  # nothing came before the first item
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    correct, answers, digits, words = [], [], [], []
    for _ in range(config["test_trials"] // TRIALS_AT_ONCE):
        streams = task.draw(TRIALS_AT_ONCE, generator)
        inputs = pad(task.build_inputs(streams, generator), (0, 0, 0, 0, 0, ANSWER_DELAY))
        spikes = simulate(body, inputs).spikes
        found = read_answers(spikes, streams.pattern_starts, config)
        correct.append((found == (streams.answers == 1)).float())
        answers.append(streams.answers)

        on, off = read_recalls(spikes, cue_starts(task, streams, RECALL), config)
        expected = codes[streams.recalls.squeeze(2)].bool()
        digits.append(((on == expected) & (off == ~expected)).float())
        distance = (on.unsqueeze(2) != codes.bool()).sum(dim=3)  # to the code of every word
        words.append((distance.argmin(dim=2) == streams.recalls.squeeze(2)).float())
    correct, answers = torch.cat(correct), torch.cat(answers)

    def accuracy(columns: Tensor) -> float:
        shares = [correct[:, columns][answers[:, columns] == answer].mean() for answer in (0, 1)]
        return (sum(shares) / 2).item()

    return {
        "store": accuracy(~kinds & later),
        "hold": accuracy(kinds),
        "recall_digits": torch.cat(digits).mean().item(),
        "recall_words": torch.cat(words).mean().item(),
    }


def test_ears(fan_out: int, config: dict) -> list[dict]:
    """The same central system with two different ears, and with a counter that is too strict."""
    tests = [("ear_a", config["at_least"]), ("ear_b", config["at_least"]), ("ear_a", 1)]
    rows = []
    for ear, at_least in tests:
        codes = random_codes(config["seeds"][ear], config)
        body = build_body(fan_out, at_least, config)
        body.plug(0, build_ear(codes, config))
        shares = judge(body, codes, config)
        text = "  ".join(f"{name} {100 * share:5.1f}%" for name, share in shares.items())
        print(f"{ear}, different from {at_least} digits on:  {text}", flush=True)
        rows.append({"ear": ear, "at_least": at_least} | shares)
    return rows


@torch.no_grad()
def test_tolerance(fan_out: int, config: dict) -> list[dict]:
    """How often two codes count as different, by the number of digits in which they differ."""
    digits, trials = config["port"]["digits"], config["test_trials"]
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    first = random_codes(config["seeds"]["ear_a"], config)
    words = len(first)
    task = build_task(((STORE, 2),), 2 * words, config, lead_jitter=0)
    starts = (task.lead_steps + config["gap"] * torch.arange(task.num_events)).expand(trials, -1)
    rows = []
    for differing in config["differing_digits"]:
        flipped = torch.rand(words, digits, generator=generator).argsort(dim=1) < differing
        ear = build_ear(torch.cat([first, (first + flipped) % 2]), config)
        word = torch.randint(words, (trials, 1), generator=generator)
        items = torch.cat([word, word + words], dim=1).unsqueeze(2)
        streams = task.arrange(items, starts)
        inputs = pad(task.build_inputs(streams, generator), (0, 0, 0, 0, 0, ANSWER_DELAY))
        row = {"differing": differing}
        for name, at_least in (("counting", config["at_least"]), ("strict", 1)):
            body = build_body(fan_out, at_least, config)
            body.plug(0, ear)
            found = read_answers(simulate(body, inputs).spikes, streams.pattern_starts, config)
            row[name] = found[:, 1].float().mean().item()
        rows.append(row)
        print(
            f"{differing:2} digits differ:  called different "
            f"{100 * row['counting']:5.1f}%, with the strict counter {100 * row['strict']:5.1f}%",
            flush=True,
        )
    return rows


def run(body: Body, inputs: Tensor, state: BodyState) -> tuple[Tensor, BodyState]:
    """Continue a simulation from a given state."""
    spikes = []
    for step_input in inputs:
        step_spikes, state = body(step_input, state)
        spikes.append(step_spikes)
    return torch.stack(spikes), state


@torch.no_grad()
def test_unplugging(fan_out: int, config: dict) -> list[dict]:
    """Take the ear out after two items, recall, put it back, and send one more item."""
    codes = random_codes(config["seeds"]["ear_a"], config)
    ear = build_ear(codes, config)
    task = build_task(UNPLUG_BLOCKS, config["words"], config, lead_jitter=0)
    rows = []
    for condition in ("always_plugged", "unplugged_for_a_while"):
        generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
        streams = task.draw(TRIALS_AT_ONCE, generator)
        inputs = pad(task.build_inputs(streams, generator), (0, 0, 0, 0, 0, ANSWER_DELAY))
        first_hold, last_hold = cue_starts(task, streams, HOLD)[0].tolist()
        out, back = first_hold + SETTLE, last_hold + SETTLE

        body = build_body(fan_out, config["at_least"], config)
        body.plug(0, ear)
        before, state = run(body, inputs[:out], body.initial_state(TRIALS_AT_ONCE))
        if condition == "always_plugged":
            between, state = run(body, inputs[out:back], state)
        else:
            body.unplug(0)
            between, state = run(body, inputs[out:back, :, :CUE_CHANNELS], state)
            body.plug(0, ear)
        after, _ = run(body, inputs[back:], state)
        spikes = torch.cat([before, between, after])

        on, off = read_recalls(spikes, cue_starts(task, streams, RECALL), config)
        expected = codes[streams.recalls.squeeze(2)].bool()
        found = read_answers(spikes, streams.pattern_starts, config)
        row = {
            "condition": condition,
            "recall_digits": ((on == expected) & (off == ~expected)).float().mean().item(),
            "false_answers": between[:, :, 0].any(dim=0).float().mean().item(),
            "last_item": (found[:, -1] == (streams.answers[:, -1] == 1)).float().mean().item(),
        }
        rows.append(row)
        print(
            f"{condition}:  recalled digits {100 * row['recall_digits']:5.1f}%  "
            f"false answers {100 * row['false_answers']:5.1f}%  "
            f"item after that {100 * row['last_item']:5.1f}%",
            flush=True,
        )
    return rows


@torch.no_grad()
def save_stream(fan_out: int, config: dict) -> None:
    """The activity of one trial: lines from the ear, memory, answer and lines sent out."""
    port = build_port(config)
    body = build_body(fan_out, config["at_least"], config)
    body.plug(0, build_ear(random_codes(config["seeds"]["ear_a"], config), config))
    task = build_task(SHOWN_BLOCKS, config["words"], config, lead_jitter=0)
    starts = task.lead_steps + config["gap"] * torch.arange(task.num_events)
    streams = task.arrange(torch.tensor(SHOWN_WORDS).reshape(1, -1, 1), starts.unsqueeze(0))
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    recording = simulate(body, task.build_inputs(streams, generator))
    states, spikes = recording.states, recording.spikes[:, 0]
    np.savez(
        DATA / "stream.npz",
        words=np.array(SHOWN_WORDS),
        instructions=np.array([kind.value for kind, _ in SHOWN_BLOCKS]),
        answers=streams.answers[0].numpy(),
        cue_starts=streams.cue_starts[0].numpy(),
        item_starts=streams.pattern_starts[0].numpy(),
        received=torch.stack([state.lines[0][0, port.on] for state in states]).numpy(),
        held=torch.stack([state.central.units.held[:, 0] for state in states]).numpy(),
        different=spikes[:, :1].numpy(),
        sent=spikes[:, 1:][:, port.on].numpy(),
    )


def save_rows(rows: list[dict], name: str) -> None:
    with open(DATA / name, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    fan_out = calibrated_fan_out()
    save_rows(test_ears(fan_out, config), "results.csv")
    print()
    save_rows(test_tolerance(fan_out, config), "tolerance.csv")
    print()
    save_rows(test_unplugging(fan_out, config), "unplug.csv")
    save_stream(fan_out, config)
    print(f"\nSaved the results in {DATA}")


if __name__ == "__main__":
    main()
