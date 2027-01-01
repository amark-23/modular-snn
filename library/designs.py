"""How each block is built, shared by the experiment that trains it and the code that loads it."""

from collections.abc import Callable

import torch

from modsnn.central import MemoryBlock
from modsnn.modules import FeedforwardModule, RecurrentModule
from modsnn.networks import Connection, Network
from modsnn.neurons import FastSigmoid, LIFNeuron
from modsnn.peripherals import CodeLayer, Ear, Listeners

CHANNELS = 8  # wires per group, and wires of each signal
SWITCH_OUTPUTS = 2  # one for on, one for off
TURNS = 2  # copies of a block that take turns
COLLECTOR_TIME_CONSTANT = 5
COUNTER_TIME_CONSTANT = 0.2  # forgets at once, so only spikes of the same step add up
COLLECTOR_DELAY = 1  # steps from a comparator to the collector


def neuron_factory(settings: dict) -> Callable[[int], LIFNeuron]:
    """Creates neuron populations of any size from time_constant and surrogate_slope."""

    def neurons(size: int) -> LIFNeuron:
        return LIFNeuron(
            size=size,
            time_constant=settings["time_constant"],
            spike_function=FastSigmoid(settings["surrogate_slope"]),
        )

    return neurons


def build_switch(settings: dict, outputs: int = SWITCH_OUTPUTS) -> MemoryBlock:
    """Keeps one digit. It reads the digit's wires and a signal."""
    return MemoryBlock(2 * CHANNELS, settings["store_neurons"], outputs, neuron_factory(settings))


def build_comparator(settings: dict) -> Network:
    """Spikes when a digit differs from what a switch holds. It reads the switch, then its wires."""
    neurons, hidden = neuron_factory(settings), settings["hidden_neurons"]
    return Network(
        components={
            "hidden": RecurrentModule(SWITCH_OUTPUTS + 2 * CHANNELS, neurons(hidden)),
            "different": FeedforwardModule(hidden, neurons(1)),
        },
        connections=[Connection("hidden", "different")],
        input_to="hidden",
        output_from="different",
    )


def build_turn_taker(settings: dict) -> MemoryBlock:
    """Reads a signal and shows whose turn it is, with one output per copy."""
    return MemoryBlock(CHANNELS, settings["store_neurons"], TURNS, neuron_factory(settings))


def build_counter(inputs: int, at_least: int) -> FeedforwardModule:
    """Spikes at every step at which at_least inputs or more spike together. Set by hand."""
    neuron = LIFNeuron(1, COUNTER_TIME_CONSTANT, full_reset=True)
    counter = FeedforwardModule(inputs, neuron)
    with torch.no_grad():
        counter.synapses.weight.fill_(1.0 / (at_least - 0.5))
        counter.synapses.bias.zero_()
    return counter.freeze()


def build_collector(inputs: int, full_reset: bool = True) -> FeedforwardModule:
    """Spikes whenever any input does. Set by hand.

    Without full_reset, simultaneous inputs pile up, and the collector continues to
    spike after they stop.
    """
    neuron = LIFNeuron(1, COLLECTOR_TIME_CONSTANT, full_reset=full_reset)
    collector = FeedforwardModule(inputs, neuron)
    with torch.no_grad():
        collector.synapses.weight.fill_(1.0)
        collector.synapses.bias.zero_()
    return collector.freeze()


def build_ear(settings: dict, groups: list[dict]) -> Ear:
    """Each group reads its number of bands with its number of neurons.

    Half of the neurons of a group forget quickly and half slowly.
    """

    def listeners(bands: int, neurons: int) -> RecurrentModule:
        fast = neurons // 2
        constants = [settings["fast"]] * fast + [settings["slow"]] * (neurons - fast)
        spike_function = FastSigmoid(settings["surrogate_slope"])
        return RecurrentModule(
            bands, LIFNeuron(neurons, time_constant=constants, spike_function=spike_function)
        )

    parts = Listeners([listeners(g["bands"], g["neurons"]) for g in groups])
    return Ear(parts, CodeLayer(parts.out_size, settings["digits"], settings["code"]))
