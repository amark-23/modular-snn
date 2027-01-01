from collections.abc import Sequence

import torch
from torch import Tensor, nn

from modsnn.core import Component
from modsnn.modules import RecurrentModule, RecurrentState


class Listeners(Component):
    """Groups of neurons that share the inputs out among them.

    The first group reads the first inputs, the second group the next ones, and so on.
    Groups are not connected to each other. Each has a fixed strength for its inputs, so
    that a group with few spikes is not drowned out.
    """

    def __init__(self, groups: Sequence[RecurrentModule]) -> None:
        super().__init__(
            in_size=sum(g.in_size for g in groups), out_size=sum(g.out_size for g in groups)
        )
        self.groups = nn.ModuleList(groups)
        self.shares = [g.in_size for g in groups]
        self.register_buffer("strengths", torch.ones(len(groups)))

    @torch.no_grad()
    def match_strengths(self, inputs: Tensor, level: float) -> None:
        """Choose strengths that bring the inputs of every group to the same level.

        inputs is (..., in_size), and level is their root mean square after scaling.
        """
        for index, part in enumerate(inputs.float().split(self.shares, dim=-1)):
            size = part.square().mean().sqrt()
            if size == 0:
                raise ValueError(f"group {index} receives no spikes")
            self.strengths[index] = level / size

    def initial_state(self, batch_size: int) -> list[RecurrentState]:
        return [group.initial_state(batch_size) for group in self.groups]

    def forward(
        self, inputs: Tensor, state: list[RecurrentState]
    ) -> tuple[Tensor, list[RecurrentState]]:
        parts = inputs.split(self.shares, dim=1)
        results = [
            group(strength * part, group_state)
            for group, strength, part, group_state in zip(
                self.groups, self.strengths, parts, state, strict=True
            )
        ]
        return torch.cat([spikes for spikes, _ in results], dim=1), [s for _, s in results]
