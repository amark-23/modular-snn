"""The blocks of this experiment and the network built from them."""

from collections.abc import Callable
from pathlib import Path

import torch
import yaml

from modsnn.modules import FeedforwardModule, RecurrentModule
from modsnn.networks import Bank, Connection, MatchUnit, MemoryBlock, Network
from modsnn.neurons import FastSigmoid, LIFNeuron

HERE = Path(__file__).parent
CHANNELS = 8  # wires per group, and wires of the signal
SWITCH_OUTPUTS = 2  # one for on, one for off
COLLECTOR_DELAY = 1  # steps from a comparator to the collector


def neuron_factory(settings: dict) -> Callable[[int], LIFNeuron]:
    def neurons(size: int) -> LIFNeuron:
        return LIFNeuron(
            size=size,
            time_constant=settings["time_constant"],
            spike_function=FastSigmoid(settings["surrogate_slope"]),
        )

    return neurons


def load_switch(config: dict) -> MemoryBlock:
    """The switch trained in experiment 07, frozen."""
    folder = (HERE / config["switch_folder"]).resolve()
    weights, settings = folder / "switch.pt", folder / "settings.yaml"
    if not weights.exists() or not settings.exists():
        raise SystemExit(f"No trained switch in {folder}. Run train.py of experiment 07 first.")
    switch_settings = yaml.safe_load(settings.read_text())["switch"]
    switch = MemoryBlock(
        2 * CHANNELS,
        switch_settings["store_neurons"],
        SWITCH_OUTPUTS,
        neuron_factory(switch_settings),
    )
    switch.load_state_dict(torch.load(weights))
    return switch.requires_grad_(False)


def build_unit(config: dict) -> MatchUnit:
    """A frozen switch with a new comparator, for one group. Both read the same wires."""
    settings = config["comparator"]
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
    return MatchUnit(load_switch(config), comparator, CHANNELS, CHANNELS, routed=False)


def build_network(unit: MatchUnit, groups: int, config: dict, full_reset: bool = True) -> Network:
    """One copy of the unit per group, and a collector that spikes whenever any of them does.

    Without full_reset, input from several units piles up in the collector, which then
    continues to spike after they stop.
    """
    neuron = LIFNeuron(1, config["comparator"]["time_constant"], full_reset=full_reset)
    collector = FeedforwardModule(groups, neuron)
    with torch.no_grad():
        collector.synapses.weight.fill_(1.0)
        collector.synapses.bias.zero_()
    return Network(
        components={
            "units": Bank(unit, groups, shared_size=CHANNELS),
            "collector": collector.freeze(),
        },
        connections=[Connection("units", "collector")],
        input_to="units",
        output_from="collector",
    )
