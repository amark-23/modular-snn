import math

import torch
from torch import Tensor

from modsnn.neurons.base import Neuron
from modsnn.neurons.surrogate import FastSigmoid, SpikeFunction


class LIFNeuron(Neuron):
    """Leaky integrate-and-fire neuron. Its state is the membrane potential.

    Each step: leak, add the input current, spike at the threshold, then
    subtract the threshold from the neurons that spiked.
    """

    def __init__(
        self,
        size: int,
        time_constant: float = 20.0,
        threshold: float = 1.0,
        spike_function: SpikeFunction | None = None,
    ) -> None:
        """time_constant is in time steps; larger values leak more slowly."""
        super().__init__(size)
        if time_constant <= 0 or threshold <= 0:
            raise ValueError("time_constant and threshold must be positive")
        self.threshold = threshold
        self.spike_function = spike_function or FastSigmoid()
        self.register_buffer("decay", torch.tensor(math.exp(-1.0 / time_constant)))

    @property
    def minimum_current(self) -> float:
        """Smallest constant current that can bring the membrane to the threshold."""
        return self.threshold * (1.0 - self.decay.item())

    def initial_state(self, batch_size: int) -> Tensor:
        return self.decay.new_zeros(batch_size, self.size)

    def forward(self, inputs: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        membrane = self.decay * state + inputs
        spikes = self.spike_function(membrane - self.threshold)
        return spikes, membrane - spikes * self.threshold
