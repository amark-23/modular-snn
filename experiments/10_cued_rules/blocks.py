"""The networks of this experiment, built from trained blocks alone."""

from library import CHANNELS, build_collector, load_match_unit, load_turn_taker
from modsnn.central import CuedSelector
from modsnn.core import Component
from modsnn.networks import Bank, Connection, Network, Router

CUE_CHANNELS = 2 * CHANNELS  # wires for the value and for the signal of a cue


def build_selector(change_wires: int) -> CuedSelector:
    """A unit of experiment 08 that reads the cues, and the turn-taker of experiment 09."""
    return CuedSelector(load_match_unit(), load_turn_taker(), change_wires)


def add_collector(comparators: Component) -> Network:
    """Connect a collector that spikes whenever any comparator does."""
    return Network(
        components={
            "comparators": comparators,
            "collector": build_collector(comparators.out_size),
        },
        connections=[Connection("comparators", "collector")],
        input_to="comparators",
        output_from="collector",
    )


def build_one_back(groups: int) -> Network:
    """The network of experiment 08. It has no channels for a cue."""
    return add_collector(Bank(load_match_unit(), groups, shared_size=CHANNELS))


def build_cued(selector: CuedSelector, groups: int) -> Network:
    """Two copies of the pattern blocks. The selector follows the cue and opens their gates."""
    block = Bank(load_match_unit(), groups, shared_size=CHANNELS)
    return add_collector(Router(selector, block, selector_only=CUE_CHANNELS))
