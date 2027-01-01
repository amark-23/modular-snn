"""The blocks of this experiment and the networks built from them."""

from collections.abc import Callable
from pathlib import Path

import torch
import yaml

from modsnn.central import MatchUnit, MemoryBlock
from modsnn.modules import FeedforwardModule
from modsnn.networks import Bank, Connection, Network
from modsnn.neurons import FastSigmoid, LIFNeuron

HERE = Path(__file__).parent
CHANNELS = 8  # wires per group, and wires of the signal


def neuron_factory(settings: dict) -> Callable[[int], LIFNeuron]:
    def neurons(size: int) -> LIFNeuron:
        return LIFNeuron(
            size=size,
            time_constant=settings["time_constant"],
            spike_function=FastSigmoid(settings["surrogate_slope"]),
        )

    return neurons


def load_switch(config: dict) -> MemoryBlock:
    """The switch trained in experiment 05, frozen."""
    folder = (HERE / config["switch_folder"]).resolve()
    weights, settings = folder / "switch.pt", folder / "settings.yaml"
    if not weights.exists() or not settings.exists():
        raise SystemExit(f"No trained switch in {folder}. Run train.py of experiment 05 first.")
    switch_settings = yaml.safe_load(settings.read_text())["switch"]
    switch = MemoryBlock(
        2 * CHANNELS, switch_settings["store_neurons"], 1, neuron_factory(switch_settings)
    )
    switch.load_state_dict(torch.load(weights))
    return switch.requires_grad_(False)


def build_unit(config: dict) -> MatchUnit:
    """A frozen switch with a new comparator, for one group."""
    settings = config["comparator"]
    neurons, hidden = neuron_factory(settings), settings["hidden_neurons"]
    comparator = Network(
        components={
            "hidden": FeedforwardModule(1 + 2 * CHANNELS, neurons(hidden)),
            "different": FeedforwardModule(hidden, neurons(1)),
        },
        connections=[Connection("hidden", "different")],
        input_to="hidden",
        output_from="different",
    )
    return MatchUnit(load_switch(config), comparator, CHANNELS, signal_channels=CHANNELS)


def build_collector(groups: int, config: dict) -> FeedforwardModule:
    """One neuron that spikes whenever any comparator does. Its weights are set by hand."""
    collector = FeedforwardModule(groups, neuron_factory(config["comparator"])(1))
    with torch.no_grad():
        collector.synapses.weight.fill_(1.0)
        collector.synapses.bias.zero_()
    return collector.freeze()


def build_modular(unit: MatchUnit, groups: int, config: dict) -> Network:
    """One copy of the unit per group, and a collector for all of them."""
    return Network(
        components={
            "units": Bank(unit, groups, shared_size=CHANNELS),
            "collector": build_collector(groups, config),
        },
        connections=[Connection("units", "collector")],
        input_to="units",
        output_from="collector",
    )


def build_ordinary(config: dict) -> MemoryBlock:
    """One recurrent network that receives all groups and learns the whole task."""
    settings = config["ordinary"]
    in_size = (settings["groups"] + 1) * CHANNELS
    return MemoryBlock(in_size, settings["store_neurons"], 1, neuron_factory(settings))
