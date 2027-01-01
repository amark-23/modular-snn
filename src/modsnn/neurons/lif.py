from collections.abc import Sequence

import torch
from torch import Tensor

from modsnn.neurons.base import Neuron
from modsnn.neurons.surrogate import FastSigmoid, SpikeFunction


class LIFNeuron(Neuron):
    """Leaky integrate-and-fire neuron. Its state is the membrane potential.

    Each step: leak, add the input current, spike at the threshold, then reset
    the neurons that spiked. The reset subtracts the threshold, so strong input
    leaves a remainder. With full_reset the potential returns to zero instead.
    """

    def __init__(
        self,
        size: int,
        time_constant: float | Sequence[float] = 20.0,
        threshold: float = 1.0,
        spike_function: SpikeFunction | None = None,
        full_reset: bool = False,
    ) -> None:
        """time_constant is in time steps; larger values leak more slowly.

        A sequence gives every neuron its own.
        """
        super().__init__(size)
        constants = torch.as_tensor(time_constant, dtype=torch.float64)
        if (constants <= 0).any() or threshold <= 0:
            raise ValueError("time_constant and threshold must be positive")
        if constants.dim() > 0 and constants.shape != (size,):
            raise ValueError("there must be one time_constant, or one per neuron")
        self.threshold = threshold
        self.full_reset = full_reset
        self.spike_function = spike_function or FastSigmoid()
        self.register_buffer("decay", torch.exp(-1.0 / constants).float())

    @property
    def minimum_current(self) -> float:
        """Smallest constant current that can bring every membrane to the threshold."""
        return self.threshold * (1.0 - self.decay.min().item())

    def initial_state(self, batch_size: int) -> Tensor:
        return self.decay.new_zeros(batch_size, self.size)

    def forward(self, inputs: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        membrane = self.decay * state + inputs
        spikes = self.spike_function(membrane - self.threshold)
        removed = membrane if self.full_reset else self.threshold
        return spikes, membrane - spikes * removed
