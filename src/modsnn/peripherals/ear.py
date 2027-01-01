from dataclasses import dataclass

import torch
from torch import Tensor

from modsnn.core import simulate
from modsnn.networks import Connection, Network
from modsnn.peripherals.code_layer import CodeLayer
from modsnn.peripherals.listeners import Listeners


@dataclass(frozen=True)
class Heard:
    codes: Tensor  # True for on, (recordings, digits)
    spikes_per_neuron: float  # of the listeners, per recording; near 0 means a deaf ear


class Ear(Network):
    """Turns a sound into a code. The code is complete when the sound is over."""

    def __init__(self, listeners: Listeners, code: CodeLayer) -> None:
        super().__init__(
            components={"listeners": listeners, "code": code},
            connections=[Connection("listeners", "code")],
            input_to="listeners",
            output_from="code",
        )

    def match_strengths(self, inputs: Tensor, level: float) -> None:
        """Adjust the listeners to the loudness of typical inputs, (..., in_size)."""
        self.components["listeners"].match_strengths(inputs, level)

    @torch.no_grad()
    def hear(self, inputs: Tensor, at_once: int = 256) -> Heard:
        """Codes at the last step of whole recordings, (time, recordings, in_size)."""
        codes, spikes = [], 0.0
        for part in inputs.split(at_once, dim=1):
            recording = simulate(self, part.float())
            codes.append(recording.spikes[-1] > 0)
            spikes += sum(state.spikes["listeners"].sum().item() for state in recording.states)
        neurons = self.components["listeners"].out_size
        return Heard(torch.cat(codes), spikes / (inputs.shape[1] * neurons))
