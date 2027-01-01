import torch

from tasks.memory import InstructedItemTask, Instruction

STORE, HOLD, RECALL = Instruction.STORE, Instruction.HOLD, Instruction.RECALL


def build_task() -> InstructedItemTask:
    return InstructedItemTask(
        5, [(STORE, 3), (HOLD, 2), (RECALL, 0)], gap_range=(25, 30), answer_steps=12
    )


def test_every_item_arrives_as_one_spike():
    task, generator = build_task(), torch.Generator().manual_seed(0)
    streams = task.draw(4, generator)

    items = task.build_inputs(streams, generator)[:, :, 24:]

    assert items.shape[2] == 5
    assert items.sum(dim=(0, 2)).tolist() == [5, 5, 5, 5]
    assert items[streams.pattern_starts[0, 0], 0].argmax() == streams.patterns[0, 0, 0]


def test_items_are_as_often_the_same_as_different():
    answers = build_task().draw(4000, torch.Generator().manual_seed(0)).answers

    assert abs(answers[:, 1:].mean().item() - 0.5) < 0.03


def test_recall_expects_the_item_kept_before_the_hold():
    streams = build_task().draw(50, torch.Generator().manual_seed(0))

    assert torch.equal(streams.recalls[:, 0], streams.patterns[:, 2])
