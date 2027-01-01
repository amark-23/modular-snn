"""Tasks on patterns of bursts: store, compare, take turns, hold and recall."""

from tasks.memory.cued_patterns import CuedPatternTask, CuedStreams
from tasks.memory.cued_turns import CuedTurnTask
from tasks.memory.instructed_items import InstructedItemTask
from tasks.memory.instructed_patterns import (
    InstructedPatternTask,
    InstructedStreams,
    Instruction,
)
from tasks.memory.pattern_stream import PatternStreamTask
from tasks.memory.rules import ONE_BACK, TWO_BACK, follow_turns
from tasks.memory.same_different import SameDifferentTask
from tasks.memory.spike_order import SpikeOrderTask
from tasks.memory.store_recall import StoreRecallTask, all_patterns
from tasks.memory.turns import TurnTask
from tasks.memory.value_stream import ValueStreamTask

__all__ = [
    "ONE_BACK",
    "TWO_BACK",
    "CuedPatternTask",
    "CuedStreams",
    "CuedTurnTask",
    "InstructedItemTask",
    "InstructedPatternTask",
    "InstructedStreams",
    "Instruction",
    "PatternStreamTask",
    "SameDifferentTask",
    "SpikeOrderTask",
    "StoreRecallTask",
    "TurnTask",
    "ValueStreamTask",
    "all_patterns",
    "follow_turns",
]
