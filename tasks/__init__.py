"""What every task shares. The tasks are in the subpackages, one per kind of input."""

from tasks.base import NOT_SCORED, Batch, Task

__all__ = ["NOT_SCORED", "Batch", "Task"]
