"""The blocks of this experiment and the networks built from them."""

from collections.abc import Callable
from pathlib import Path

import torch
import yaml

from modsnn.core import Component
from modsnn.modules import FeedforwardModule, RecurrentModule
from modsnn.networks import Bank, Connection, MatchUnit, MemoryBlock, Network, Router
from modsnn.neurons import FastSigmoid, LIFNeuron

HERE = Path(__file__).parent
CHANNELS = 8  # wires per group, and wires of the signal
SWITCH_OUTPUTS = 2  # one for on, one for off
TURNS = 2  # copies of the pattern blocks that take turns
COLLECTOR_DELAY = 1  # steps from a comparator to the collector


def neuron_factory(settings: dict) -> Callable[[int], LIFNeuron]:
    def neurons(size: int) -> LIFNeuron:
        return LIFNeuron(
            size=size,
            time_constant=settings["time_constant"],
            spike_function=FastSigmoid(settings["surrogate_slope"]),
        )

    return neurons


def build_turn_taker(config: dict) -> MemoryBlock:
    """Reads the signal and shows whose turn it is, with one output per copy."""
    settings = config["turn_taker"]
    return MemoryBlock(CHANNELS, settings["store_neurons"], TURNS, neuron_factory(settings))


def read_settings(folder: Path, experiment: str) -> dict:
    path = folder / "settings.yaml"
    if not path.exists():
        raise SystemExit(f"No trained blocks in {folder}. Run train.py of experiment {experiment}.")
    return yaml.safe_load(path.read_text())


def load_unit(config: dict) -> MatchUnit:
    """The switch of experiment 07 and the comparator of experiment 08, frozen."""
    unit_folder = (HERE / config["unit_folder"]).resolve()
    unit_settings = read_settings(unit_folder, "08")
    switch_folder = (unit_folder.parent / unit_settings["switch_folder"]).resolve()
    switch_settings = read_settings(switch_folder, "07")["switch"]

    switch = MemoryBlock(
        2 * CHANNELS,
        switch_settings["store_neurons"],
        SWITCH_OUTPUTS,
        neuron_factory(switch_settings),
    )
    switch.load_state_dict(torch.load(switch_folder / "switch.pt"))

    comparator_settings = unit_settings["comparator"]
    neurons, hidden = neuron_factory(comparator_settings), comparator_settings["hidden_neurons"]
    comparator = Network(
        components={
            "hidden": RecurrentModule(SWITCH_OUTPUTS + 2 * CHANNELS, neurons(hidden)),
            "different": FeedforwardModule(hidden, neurons(1)),
        },
        connections=[Connection("hidden", "different")],
        input_to="hidden",
        output_from="different",
    )
    comparator.load_state_dict(torch.load(unit_folder / "comparator.pt"))
    unit = MatchUnit(switch, comparator, CHANNELS, CHANNELS, routed=False)
    return unit.requires_grad_(False)


def add_collector(comparators: Component, time_constant: float) -> Network:
    """Connect a collector that spikes whenever any comparator does."""
    collector = FeedforwardModule(
        comparators.out_size, LIFNeuron(1, time_constant, full_reset=True)
    )
    with torch.no_grad():
        collector.synapses.weight.fill_(1.0)
        collector.synapses.bias.zero_()
    return Network(
        components={"comparators": comparators, "collector": collector.freeze()},
        connections=[Connection("comparators", "collector")],
        input_to="comparators",
        output_from="collector",
    )


def build_one_back(unit: MatchUnit, groups: int, config: dict) -> Network:
    """The network of experiment 08: every pattern goes to the same copy."""
    comparators = Bank(unit, groups, shared_size=CHANNELS)
    return add_collector(comparators, config["turn_taker"]["time_constant"])


def build_two_back(unit: MatchUnit, turn_taker: MemoryBlock, groups: int, config: dict) -> Network:
    """Two copies of the blocks of experiment 08 that receive the patterns in turn."""
    comparators = Router(turn_taker, Bank(unit, groups, shared_size=CHANNELS))
    return add_collector(comparators, config["turn_taker"]["time_constant"])
