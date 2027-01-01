"""The unit that this experiment trains, and the network built from it."""

from library import CHANNELS, build_collector, build_comparator, load_switch
from modsnn.central import MatchUnit
from modsnn.networks import Bank, Connection, Network


def build_unit(config: dict) -> MatchUnit:
    """A new comparator with the trained switch, for one group. Both read the same wires."""
    comparator = build_comparator(config["comparator"])
    return MatchUnit(load_switch(), comparator, CHANNELS, CHANNELS, routed=False)


def build_network(unit: MatchUnit, groups: int, full_reset: bool = True) -> Network:
    """One copy of the unit per group, and a collector that spikes whenever any of them does."""
    return Network(
        components={
            "units": Bank(unit, groups, shared_size=CHANNELS),
            "collector": build_collector(groups, full_reset),
        },
        connections=[Connection("units", "collector")],
        input_to="units",
        output_from="collector",
    )
