"""The networks of this experiment, built from trained blocks alone."""

import torch
from trained_blocks import CHANNELS, load_turn_taker, load_unit

from modsnn.core import Component
from modsnn.modules import FeedforwardModule
from modsnn.networks import Bank, Connection, CuedSelector, Network, Router
from modsnn.neurons import LIFNeuron

CUE_CHANNELS = 2 * CHANNELS  # wires for the value and for the signal of a cue
COLLECTOR_TIME_CONSTANT = 5
COLLECTOR_DELAY = 1  # steps from a comparator to the collector


def build_selector(change_wires: int, config: dict) -> CuedSelector:
    """A unit of experiment 08 that reads the cues, and the turn-taker of experiment 09."""
    return CuedSelector(load_unit(config), load_turn_taker(config), change_wires)


def add_collector(comparators: Component) -> Network:
    """Connect a collector that spikes whenever any comparator does."""
    neuron = LIFNeuron(1, COLLECTOR_TIME_CONSTANT, full_reset=True)
    collector = FeedforwardModule(comparators.out_size, neuron)
    with torch.no_grad():
        collector.synapses.weight.fill_(1.0)
        collector.synapses.bias.zero_()
    return Network(
        components={"comparators": comparators, "collector": collector.freeze()},
        connections=[Connection("comparators", "collector")],
        input_to="comparators",
        output_from="collector",
    )


def build_one_back(groups: int, config: dict) -> Network:
    """The network of experiment 08. It has no channels for a cue."""
    return add_collector(Bank(load_unit(config), groups, shared_size=CHANNELS))


def build_cued(selector: CuedSelector, groups: int, config: dict) -> Network:
    """Two copies of the pattern blocks. The selector follows the cue and opens their gates."""
    block = Bank(load_unit(config), groups, shared_size=CHANNELS)
    return add_collector(Router(selector, block, selector_only=CUE_CHANNELS))
