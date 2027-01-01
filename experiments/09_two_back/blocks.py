"""The networks of this experiment."""

from library import CHANNELS, build_collector, load_match_unit
from modsnn.central import MemoryBlock
from modsnn.core import Component
from modsnn.networks import Bank, Connection, Network, Router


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
    """The network of experiment 08: every pattern goes to the same copy."""
    return add_collector(Bank(load_match_unit(), groups, shared_size=CHANNELS))


def build_two_back(turn_taker: MemoryBlock, groups: int) -> Network:
    """Two copies of the blocks of experiment 08 that receive the patterns in turn."""
    return add_collector(Router(turn_taker, Bank(load_match_unit(), groups, shared_size=CHANNELS)))
