"""The switch of experiment 05, for comparison."""

from pathlib import Path

import torch
import yaml

from library import build_switch
from modsnn.central import MemoryBlock

HERE = Path(__file__).parent


def load_old_switch(config: dict) -> MemoryBlock | None:
    """The switch of experiment 05, which has one output, or None if it is not there."""
    folder = (HERE / config["old_switch_folder"]).resolve()
    weights, settings = folder / "switch.pt", folder / "settings.yaml"
    if not weights.exists() or not settings.exists():
        return None
    switch = build_switch(yaml.safe_load(settings.read_text())["switch"], outputs=1)
    switch.load_state_dict(torch.load(weights))
    return switch.requires_grad_(False)
