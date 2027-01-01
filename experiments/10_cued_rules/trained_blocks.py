"""Load the blocks that earlier experiments trained. All of them are frozen."""

from collections.abc import Callable
from pathlib import Path

import torch
import yaml

from modsnn.modules import FeedforwardModule, RecurrentModule
from modsnn.networks import Connection, MatchUnit, MemoryBlock, Network
from modsnn.neurons import FastSigmoid, LIFNeuron

HERE = Path(__file__).parent
CHANNELS = 8  # wires per group, and wires of each signal
SWITCH_OUTPUTS = 2  # one for on, one for off
TURNS = 2  # copies of the pattern blocks that take turns


def neuron_factory(settings: dict) -> Callable[[int], LIFNeuron]:
    def neurons(size: int) -> LIFNeuron:
        return LIFNeuron(
            size=size,
            time_constant=settings["time_constant"],
            spike_function=FastSigmoid(settings["surrogate_slope"]),
        )

    return neurons


def read_settings(folder: Path, experiment: str) -> dict:
    path = folder / "settings.yaml"
    if not path.exists():
        raise SystemExit(f"No trained blocks in {folder}. Run train.py of experiment {experiment}.")
    return yaml.safe_load(path.read_text())


def comparator_settings(config: dict) -> dict:
    """The settings of experiment 08, which also say how to read an answer."""
    return read_settings((HERE / config["comparator_folder"]).resolve(), "08")


def load_switch(config: dict) -> MemoryBlock:
    """The switch of experiment 07."""
    folder = (HERE / config["switch_folder"]).resolve()
    settings = read_settings(folder, "07")["switch"]
    switch = MemoryBlock(
        2 * CHANNELS, settings["store_neurons"], SWITCH_OUTPUTS, neuron_factory(settings)
    )
    switch.load_state_dict(torch.load(folder / "switch.pt"))
    return switch.requires_grad_(False)


def load_unit(config: dict) -> MatchUnit:
    """The switch of experiment 07 with the comparator of experiment 08."""
    settings = comparator_settings(config)["comparator"]
    neurons, hidden = neuron_factory(settings), settings["hidden_neurons"]
    comparator = Network(
        components={
            "hidden": RecurrentModule(SWITCH_OUTPUTS + 2 * CHANNELS, neurons(hidden)),
            "different": FeedforwardModule(hidden, neurons(1)),
        },
        connections=[Connection("hidden", "different")],
        input_to="hidden",
        output_from="different",
    )
    folder = (HERE / config["comparator_folder"]).resolve()
    comparator.load_state_dict(torch.load(folder / "comparator.pt"))
    unit = MatchUnit(load_switch(config), comparator, CHANNELS, CHANNELS, routed=False)
    return unit.requires_grad_(False)


def load_turn_taker(config: dict) -> MemoryBlock:
    """The turn-taker of experiment 09, which passes the turn at every signal."""
    folder = (HERE / config["turn_taker_folder"]).resolve()
    settings = read_settings(folder, "09")["turn_taker"]
    turn_taker = MemoryBlock(CHANNELS, settings["store_neurons"], TURNS, neuron_factory(settings))
    turn_taker.load_state_dict(torch.load(folder / "turn_taker.pt"))
    return turn_taker.requires_grad_(False)
