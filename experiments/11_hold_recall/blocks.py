"""The network of this experiment, built from trained blocks alone."""

from library import CHANNELS, build_collector, load_comparator, load_switch
from modsnn.central import GatedUnit, InstructedMemory


def build_network(groups: int, always_store: bool = False) -> InstructedMemory:
    """Two switches for the instruction, and one switch and comparator per group."""
    return InstructedMemory(
        switch=load_switch(),
        unit=GatedUnit(load_switch(), load_comparator()),
        collector=build_collector(groups),
        groups=groups,
        channels=CHANNELS,
        always_store=always_store,
    )
