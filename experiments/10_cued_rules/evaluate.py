"""Test the networks on streams in which a cue changes the rule.

Saves results.csv, positions.npz and stream.npz in data/.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from blocks import (
    COLLECTOR_DELAY,
    build_cued,
    build_one_back,
    build_selector,
)
from torch import Tensor
from torch.nn.functional import pad
from trained_blocks import CHANNELS, TURNS, comparator_settings

from modsnn.core import Component, simulate
from modsnn.networks import CuedSelector
from tasks import NOT_SCORED, ONE_BACK, TWO_BACK, CuedPatternTask, CuedStreams
from training import recent_counts

HERE = Path(__file__).parent
DATA = HERE / "data"
TRIALS_AT_ONCE = 100  # keeps memory use low for long streams
RULE_NAMES = {ONE_BACK: "one_back", TWO_BACK: "two_back"}
SHOWN_RULES = (ONE_BACK, TWO_BACK, ONE_BACK)
SHOWN_VALUES = (1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1)
STREAM_GAP = 30


@dataclass(frozen=True)
class Judgement:
    """One entry per trial and pattern."""

    correct: Tensor
    answers: Tensor  # the correct answers, or NOT_SCORED
    rules: Tensor

    def share(self, selected: Tensor) -> float:
        """Share of correct answers among the selected patterns that are scored."""
        return self.correct[selected & (self.answers != NOT_SCORED)].mean().item()


def calibrated_selector(config: dict) -> CuedSelector:
    path = DATA / "calibration.yaml"
    if not path.exists():
        raise SystemExit(f"Not calibrated yet.\nRun first: python {HERE / 'calibrate.py'}")
    return build_selector(yaml.safe_load(path.read_text())["change_wires"], config)


def build_network(condition: str, groups: int, config: dict) -> Component:
    if condition == "experiment_08":
        return build_one_back(groups, config)
    selector = calibrated_selector(config)
    if condition == "rule_cut":
        selector.rule.memory.cut_loop()
    return build_cued(selector, groups, config)


def build_task(groups: int, gap: int, config: dict) -> CuedPatternTask:
    return CuedPatternTask(
        num_groups=groups,
        num_blocks=config["test_blocks"],
        patterns_per_block=config["patterns_per_block"],
        gap_range=(gap, gap),
        answer_steps=comparator_settings(config)["answer_steps"],
        channels_per_group=CHANNELS,
    )


@torch.no_grad()
def judge(network: Component, task: CuedPatternTask, config: dict) -> Judgement:
    threshold = comparator_settings(config)["spike_threshold"]
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    correct, answers, rules = [], [], []
    for _ in range(config["test_trials"] // TRIALS_AT_ONCE):
        streams = task.draw(TRIALS_AT_ONCE, generator)
        inputs = task.build(streams, generator).inputs
        inputs = inputs[:, :, task.in_size - network.in_size :]  # experiment 08 reads no cue
        inputs = pad(inputs, (0, 0, 0, 0, 0, COLLECTOR_DELAY))
        spikes = simulate(network, inputs).spikes[COLLECTOR_DELAY:, :, 0]
        counts = recent_counts(spikes, task.answer_steps)
        trials = torch.arange(TRIALS_AT_ONCE).unsqueeze(1)
        fired = counts[streams.pattern_starts + task.answer_steps - 1, trials] > threshold
        correct.append((fired == (streams.answers == 1)).float())
        answers.append(streams.answers)
        rules.append(streams.rules.repeat_interleave(task.patterns_per_block, dim=1))
    return Judgement(torch.cat(correct), torch.cat(answers), torch.cat(rules))


def test_networks(config: dict) -> tuple[list[dict], dict[str, np.ndarray]]:
    """One row per network, gap and rule, and the accuracy by position after a change of rule."""
    controls = config["control_groups"]
    tests = [("cued", groups) for groups in config["test_groups"]]
    tests += [("experiment_08", controls), ("rule_cut", controls)]
    rows, positions = [], {}
    for condition, groups in tests:
        network = build_network(condition, groups, config)
        for gap in config["test_gaps"]:
            result = judge(network, build_task(groups, gap, config), config)
            comparable = torch.arange(result.correct.shape[1]) >= TURNS
            for rule, name in RULE_NAMES.items():
                under_rule = (result.rules == rule) & comparable
                same = result.share(under_rule & (result.answers == 0))
                different = result.share(under_rule & (result.answers == 1))
                accuracy = (same + different) / 2
                print(
                    f"{condition:13} {groups} groups, gap {gap:2}, {name}:  "
                    f"same {100 * same:5.1f}%  different {100 * different:5.1f}%  "
                    f"mean {100 * accuracy:5.1f}%",
                    flush=True,
                )
                rows.append(
                    {"condition": condition, "groups": groups, "gap": gap, "rule": name}
                    | {"same": same, "different": different, "accuracy": accuracy}
                )
            if (groups, gap) == (controls, config["position_gap"]):
                positions |= after_change(result, condition, config["patterns_per_block"])
    return rows, positions


def after_change(result: Judgement, condition: str, block_length: int) -> dict[str, np.ndarray]:
    """Accuracy by position in the block, in all blocks but the first. Empty where not scored."""
    index = torch.arange(result.correct.shape[1])
    shares = {}
    for rule, name in RULE_NAMES.items():
        shares[f"{condition}_{name}"] = np.array(
            [
                result.share(
                    (result.rules == rule)
                    & (index >= block_length)
                    & (index % block_length == position)
                )
                for position in range(block_length)
            ]
        )
    return shares


@torch.no_grad()
def save_stream(config: dict) -> None:
    """Average activity of the network for one group while it follows one fixed stream."""
    trials, blocks = config["test_trials"] // 2, len(SHOWN_RULES)
    length = len(SHOWN_VALUES) // blocks
    task = CuedPatternTask(
        num_groups=1,
        num_blocks=blocks,
        patterns_per_block=length,
        gap_range=(STREAM_GAP, STREAM_GAP),
        answer_steps=comparator_settings(config)["answer_steps"],
        lead_jitter=0,
        channels_per_group=CHANNELS,
    )
    patterns = torch.tensor(SHOWN_VALUES).reshape(1, -1, 1).bool().expand(trials, -1, 1)
    rules = torch.tensor(SHOWN_RULES).expand(trials, -1)
    events = task.lead_steps + STREAM_GAP * torch.arange(blocks * (length + 1))
    events = events.reshape(blocks, length + 1)
    streams = CuedStreams(
        patterns=patterns,
        rules=rules,
        cue_starts=events[:, 0].expand(trials, -1),
        pattern_starts=events[:, 1:].flatten().expand(trials, -1),
        answers=task.answers(patterns, rules),
    )
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    batch = task.build(streams, generator)
    recording = simulate(build_network("cued", 1, config), batch.inputs)
    routers = [state.components["comparators"] for state in recording.states]
    held = torch.stack([router.copies.held for router in routers])
    np.savez(
        DATA / "stream.npz",
        values=np.array(SHOWN_VALUES),
        rules=np.array(SHOWN_RULES),
        answers=streams.answers[0].numpy(),
        cue_starts=streams.cue_starts[0].numpy(),
        pattern_starts=streams.pattern_starts[0].numpy(),
        rule=torch.stack([r.selector.rule.held for r in routers]).mean(dim=1).numpy(),
        changed=torch.stack([r.selector.changed for r in routers]).mean(dim=1).numpy(),
        turns=torch.stack([router.gates for router in routers]).mean(dim=1).numpy(),
        held=held.reshape(len(held), trials, TURNS, -1).mean(dim=1).numpy(),
        different=recording.spikes.mean(dim=1).numpy(),
    )


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    rows, positions = test_networks(config)
    with open(DATA / "results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez(DATA / "positions.npz", **positions)
    save_stream(config)


if __name__ == "__main__":
    main()
