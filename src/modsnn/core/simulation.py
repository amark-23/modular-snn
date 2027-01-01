from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from modsnn.core.component import Component


@dataclass(frozen=True)
class Recording:
    """Everything a component produced during a simulation."""

    spikes: Tensor  # (time, batch, out_size)
    states: list[Any]  # one state per time step


def simulate(component: Component, inputs: Tensor) -> Recording:
    """Run a component from rest over inputs shaped (time, batch, in_size)."""
    state = component.initial_state(batch_size=inputs.shape[1])
    spikes, states = [], []
    for step_input in inputs:
        step_spikes, state = component(step_input, state)
        spikes.append(step_spikes)
        states.append(state)
    return Recording(spikes=torch.stack(spikes), states=states)
