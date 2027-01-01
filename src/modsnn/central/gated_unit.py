import torch
from torch import Tensor

from modsnn.central.match_unit import MatchState
from modsnn.core import Component


class GatedUnit(Component):
    """A memory and a comparator for one input group, with a gate in front of the memory.

    While the gate is open, every input is compared and then stored. While it is
    closed, inputs are compared with what the memory holds and leave it unchanged.

    The input is [channels of the group and its signal, gate]. The output is
    [output of the comparator, what the memory holds].
    """

    def __init__(self, memory: Component, comparator: Component) -> None:
        if comparator.in_size != memory.out_size + memory.in_size:
            raise ValueError("the comparator must read the memory and the memory's channels")
        super().__init__(in_size=memory.in_size + 1, out_size=comparator.out_size + memory.out_size)
        self.memory = memory
        self.comparator = comparator

    def initial_state(self, batch_size: int) -> MatchState:
        reference = next(self.parameters())
        return MatchState(
            memory=self.memory.initial_state(batch_size),
            comparator=self.comparator.initial_state(batch_size),
            held=reference.new_zeros(batch_size, self.memory.out_size),
        )

    def forward(self, inputs: Tensor, state: MatchState) -> tuple[Tensor, MatchState]:
        channels, gate = inputs[:, :-1], inputs[:, -1:]
        held, memory_state = self.memory(channels * gate, state.memory)
        different, comparator_state = self.comparator(
            torch.cat([state.held, channels], dim=1), state.comparator
        )
        spikes = torch.cat([different, held], dim=1)
        return spikes, MatchState(memory_state, comparator_state, held)
