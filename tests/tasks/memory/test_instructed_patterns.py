import pytest
import torch

from tasks import NOT_SCORED
from tasks.memory import InstructedPatternTask, Instruction

STORE, HOLD, RECALL = Instruction.STORE, Instruction.HOLD, Instruction.RECALL


def build_task(blocks, num_groups: int = 1) -> InstructedPatternTask:
    return InstructedPatternTask(num_groups, blocks, gap_range=(25, 30), answer_steps=12)


def arrange(blocks, values: list[int]):
    task = build_task(blocks)
    patterns = torch.tensor(values).reshape(1, -1, 1).bool()
    return task.arrange(patterns, 30 * torch.arange(task.num_events).unsqueeze(0))


def test_hold_compares_with_the_pattern_that_was_kept():
    streams = arrange([(STORE, 2), (HOLD, 3), (RECALL, 0)], [0, 1, 0, 0, 1])

    assert streams.answers.tolist() == [[0, 1, 1, 1, 0]]
    assert streams.recalls.flatten().tolist() == [True]


def test_first_pattern_stored_after_a_hold_is_not_scored():
    streams = arrange([(STORE, 1), (HOLD, 1), (STORE, 2)], [0, 1, 1, 0])

    assert streams.answers.tolist() == [[0, 1, NOT_SCORED, 1]]


def test_events_are_placed_in_order():
    streams = arrange([(STORE, 2), (RECALL, 0), (STORE, 1)], [0, 1, 0])

    assert streams.cue_starts.tolist() == [[0, 90, 120]]
    assert streams.pattern_starts.tolist() == [[30, 60, 150]]
    assert streams.answers.tolist() == [[0, 1, 1]]


def test_inputs_have_the_declared_shape():
    task = build_task([(STORE, 2), (HOLD, 2), (RECALL, 0)], num_groups=4)
    generator = torch.Generator().manual_seed(0)

    inputs = task.build_inputs(task.draw(5, generator), generator)

    assert inputs.shape == (task.num_steps, 5, 8 * 8)


@pytest.mark.parametrize("blocks", [[(HOLD, 2)], [(STORE, 1), (RECALL, 1)]])
def test_rejects_impossible_blocks(blocks):
    with pytest.raises(ValueError):
        build_task(blocks)
