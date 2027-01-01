"""The new switch, and the old one for comparison."""

from pathlib import Path

import torch
import yaml

from modsnn.networks import MemoryBlock
from modsnn.neurons import FastSigmoid, LIFNeuron

HERE = Path(__file__).parent
CHANNELS = 8  # wires of the group, and wires of the signal


def build_switch(settings: dict, outputs: int) -> MemoryBlock:
    def neurons(size: int) -> LIFNeuron:
        return LIFNeuron(
            size=size,
            time_constant=settings["time_constant"],
            spike_function=FastSigmoid(settings["surrogate_slope"]),
        )

    return MemoryBlock(2 * CHANNELS, settings["store_neurons"], outputs, neurons)


def load_old_switch(config: dict) -> MemoryBlock | None:
    """The switch of experiment 05, which has one output, or None if it is not there."""
    folder = (HERE / config["old_switch_folder"]).resolve()
    weights, settings = folder / "switch.pt", folder / "settings.yaml"
    if not weights.exists() or not settings.exists():
        return None
    switch = build_switch(yaml.safe_load(settings.read_text())["switch"], outputs=1)
    switch.load_state_dict(torch.load(weights))
    return switch.requires_grad_(False)
