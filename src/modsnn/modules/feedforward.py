from typing import Any

from torch import Tensor, nn

from modsnn.modules.base import SpikingModule
from modsnn.neurons import Neuron


class FeedforwardModule(SpikingModule):
    """One layer of trainable synapses feeding a neuron population."""

    def __init__(self, in_size: int, neuron: Neuron) -> None:
        super().__init__(in_size=in_size, out_size=neuron.size)
        self.synapses = nn.Linear(in_size, neuron.size)
        self.neuron = neuron

    def initial_state(self, batch_size: int) -> Any:
        return self.neuron.initial_state(batch_size)

    def forward(self, inputs: Tensor, state: Any) -> tuple[Tensor, Any]:
        return self.neuron(self.synapses(inputs), state)
