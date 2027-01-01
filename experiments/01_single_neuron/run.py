"""Simulate one LIF neuron under three inputs and save the results to data/results.npz."""

from pathlib import Path

import numpy as np
import torch
import yaml

from modsnn.core import simulate
from modsnn.neurons import LIFNeuron

HERE = Path(__file__).parent


def membrane_and_spikes(neuron: LIFNeuron, inputs: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    recording = simulate(neuron, inputs)
    return torch.stack(recording.states).squeeze(1).numpy(), recording.spikes.squeeze(1).numpy()


def constant_input(cfg: dict, threshold: float) -> dict[str, np.ndarray]:
    relative = torch.tensor(cfg["relative_currents"])
    neuron = LIFNeuron(len(relative), cfg["time_constant"], threshold)
    inputs = (relative * neuron.minimum_current).expand(cfg["steps"], 1, -1)
    membrane, spikes = membrane_and_spikes(neuron, inputs)
    return {"constant_membrane": membrane, "constant_spikes": spikes}


def pulse_pair(cfg: dict, threshold: float) -> dict[str, np.ndarray]:
    inputs = torch.zeros(cfg["steps"], 1, 1)
    inputs[[cfg["first_pulse"], cfg["first_pulse"] + cfg["gap"]]] = cfg["amplitude"]
    runs = [
        membrane_and_spikes(LIFNeuron(1, tau, threshold), inputs) for tau in cfg["time_constants"]
    ]
    return {
        "pulse_membrane": np.concatenate([membrane for membrane, _ in runs], axis=1),
        "pulse_spikes": np.concatenate([spikes for _, spikes in runs], axis=1),
    }


def firing_rate(cfg: dict, threshold: float) -> dict[str, np.ndarray]:
    currents = torch.linspace(0, cfg["max_current"], cfg["points"])
    inputs = currents.expand(cfg["steps"], 1, -1)
    rates = [
        simulate(LIFNeuron(len(currents), tau, threshold), inputs).spikes.mean(dim=(0, 1)).numpy()
        for tau in cfg["time_constants"]
    ]
    return {"rate_currents": currents.numpy(), "rates": np.stack(rates, axis=1)}


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    threshold = config["threshold"]
    results = {
        **constant_input(config["constant_input"], threshold),
        **pulse_pair(config["pulse_pair"], threshold),
        **firing_rate(config["firing_rate"], threshold),
    }
    output = HERE / "data" / "results.npz"
    output.parent.mkdir(exist_ok=True)
    np.savez(output, **results)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
