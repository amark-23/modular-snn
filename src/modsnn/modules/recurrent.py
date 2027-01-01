from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from modsnn.modules.base import SpikingModule
from modsnn.neurons import Neuron


@dataclass(frozen=True)
class RecurrentState:
    """Neuron state, and the spikes that reach the loop on the next step."""

    neuron: Any
    spikes: Tensor


class RecurrentModule(SpikingModule):
    """A neuron population that receives input spikes and its own spikes from the previous step."""

    def __init__(self, in_size: int, neuron: Neuron) -> None:
        super().__init__(in_size=in_size, out_size=neuron.size)
        self.synapses = nn.Linear(in_size, neuron.size)
        self.loop = nn.Linear(neuron.size, neuron.size, bias=False)
        self.neuron = neuron

    def cut_loop(self) -> None:
        """Permanently remove the connections between the neurons."""
        with torch.no_grad():
            self.loop.weight.zero_()

    def initial_state(self, batch_size: int) -> RecurrentState:
        return RecurrentState(
            neuron=self.neuron.initial_state(batch_size),
            spikes=self.loop.weight.new_zeros(batch_size, self.out_size),
        )

    def forward(self, inputs: Tensor, state: RecurrentState) -> tuple[Tensor, RecurrentState]:
        current = self.synapses(inputs) + self.loop(state.spikes)
        spikes, neuron_state = self.neuron(current, state.neuron)
        return spikes, RecurrentState(neuron=neuron_state, spikes=spikes)
