import torch

from tasks import NOT_SCORED
from tasks.memory import ONE_BACK, TWO_BACK, CuedPatternTask


def build_task(num_groups: int = 1) -> CuedPatternTask:
    return CuedPatternTask(
        num_groups, num_blocks=2, patterns_per_block=3, gap_range=(25, 30), answer_steps=12
    )


def answers(values: list[int], rules: list[int]) -> list[float]:
    patterns = torch.tensor(values).reshape(1, -1, 1).bool()
    return build_task().answers(patterns, torch.tensor([rules])).flatten().tolist()


def test_answers_follow_the_rule_of_each_block():
    assert answers([1, 0, 0, 1, 0, 0], [ONE_BACK, TWO_BACK]) == [0, 1, 0, NOT_SCORED, 0, 1]
    assert answers([1, 0, 1, 1, 0, 0], [TWO_BACK, ONE_BACK]) == [0, 0, 0, 0, 1, 0]


def test_drawn_patterns_are_as_often_the_same_as_different():
    streams = build_task(num_groups=4).draw(2000, torch.Generator().manual_seed(0))
    later = streams.answers[:, 2:]

    assert abs(later[later != NOT_SCORED].mean().item() - 0.5) < 0.03


def test_samples_have_the_declared_shape():
    task = build_task(num_groups=4)

    batch = task.sample(5, torch.Generator().manual_seed(0))

    assert batch.inputs.shape == (task.num_steps, 5, task.in_size)
    assert batch.labels.shape == (task.num_steps, 5, 1)
