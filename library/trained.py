"""Load trained blocks from the experiments that trained them. All of them are frozen."""

from pathlib import Path

import torch
import yaml

from library.designs import CHANNELS, build_comparator, build_switch, build_turn_taker
from modsnn.central import MatchUnit, MemoryBlock
from modsnn.networks import Network

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
TRAINED_IN = {
    "switch": "07_fast_switch",
    "comparator": "08_pattern_stream",
    "turn_taker": "09_two_back",
}


def _read(block: str) -> tuple[dict, dict]:
    """The settings of the experiment that trained a block, and the block's weights."""
    folder = EXPERIMENTS / TRAINED_IN[block] / "data"
    settings, weights = folder / "settings.yaml", folder / f"{block}.pt"
    if not settings.exists() or not weights.exists():
        raise SystemExit(
            f"The trained {block} is missing.\nRun: python experiments/{TRAINED_IN[block]}/train.py"
        )
    return yaml.safe_load(settings.read_text()), torch.load(weights)


def load_switch() -> MemoryBlock:
    settings, weights = _read("switch")
    switch = build_switch(settings["switch"])
    switch.load_state_dict(weights)
    return switch.requires_grad_(False)


def load_comparator() -> Network:
    settings, weights = _read("comparator")
    comparator = build_comparator(settings["comparator"])
    comparator.load_state_dict(weights)
    return comparator.requires_grad_(False)


def load_match_unit() -> MatchUnit:
    """A switch and a comparator for one group. Both read the same wires."""
    unit = MatchUnit(load_switch(), load_comparator(), CHANNELS, CHANNELS, routed=False)
    return unit.requires_grad_(False)


def load_turn_taker() -> MemoryBlock:
    settings, weights = _read("turn_taker")
    turn_taker = build_turn_taker(settings["turn_taker"])
    turn_taker.load_state_dict(weights)
    return turn_taker.requires_grad_(False)


def answer_reading() -> dict:
    """How to read the comparator: answer_steps and spike_threshold, as in its training."""
    settings, _ = _read("comparator")
    return {key: settings[key] for key in ("answer_steps", "spike_threshold")}
