"""The trained blocks: how each is built and loaded. Also a fixed rule to compare an ear with."""

from library.designs import (
    CHANNELS,
    COLLECTOR_DELAY,
    SWITCH_OUTPUTS,
    TURNS,
    build_collector,
    build_comparator,
    build_counter,
    build_ear,
    build_switch,
    build_turn_taker,
    neuron_factory,
)
from library.simple_code import SimpleCode
from library.trained import (
    answer_reading,
    load_comparator,
    load_match_unit,
    load_switch,
    load_turn_taker,
)

__all__ = [
    "CHANNELS",
    "COLLECTOR_DELAY",
    "SWITCH_OUTPUTS",
    "SimpleCode",
    "TURNS",
    "answer_reading",
    "build_collector",
    "build_comparator",
    "build_counter",
    "build_ear",
    "build_switch",
    "build_turn_taker",
    "load_comparator",
    "load_match_unit",
    "load_switch",
    "load_turn_taker",
    "neuron_factory",
]
