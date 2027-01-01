"""Draw figures/single_neuron.png from data/results.npz."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.axes import Axes

HERE = Path(__file__).parent
COLORS = ["#0072B2", "#D55E00", "#117A5B"]
STYLES = ["-", "--", "-."]
GREY = "#6B6B6B"


def draw_traces(ax: Axes, membrane: np.ndarray, spikes: np.ndarray, labels: list[str]) -> None:
    """Membrane potentials, with a row of spike ticks above the threshold for each trace."""
    for i, label in enumerate(labels):
        ax.plot(membrane[:, i], STYLES[i], color=COLORS[i], lw=1.6, label=label)
        times = np.flatnonzero(spikes[:, i])
        ax.plot(times, np.full(len(times), 1.14 + 0.12 * i), "|", color=COLORS[i], ms=8, mew=1.8)
    ax.axhline(1.0, color=GREY, lw=0.9, ls=":", label="Threshold")
    ax.set(xlabel="Time step", ylabel="Membrane potential", yticks=[0, 0.25, 0.5, 0.75, 1.0])
    ax.margins(x=0.02)
    ax.set_ylim(-0.05, 1.5)


def draw_rates(ax: Axes, currents: np.ndarray, rates: np.ndarray, labels: list[str]) -> None:
    for i, label in enumerate(labels):
        ax.plot(currents, rates[:, i], STYLES[i], color=COLORS[i], lw=1.6, label=label)
    ax.set(xlabel="Input current per step", ylabel="Spikes per step")
    ax.margins(0.04)


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    data = np.load(HERE / "data" / "results.npz")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 1, figsize=(7, 8.4), layout="constrained")

    constant, pulse, rate = (config[k] for k in ("constant_input", "pulse_pair", "firing_rate"))
    draw_traces(
        axes[0],
        data["constant_membrane"],
        data["constant_spikes"],
        [f"{r:g}× minimum current" for r in constant["relative_currents"]],
    )
    axes[0].set_title("a  Input must outpace the leak to cause spikes", loc="left")
    draw_traces(
        axes[1],
        data["pulse_membrane"],
        data["pulse_spikes"],
        [f"Time constant {tau}" for tau in pulse["time_constants"]],
    )
    axes[1].set_title("b  A slow leak lets the neuron link two separate pulses", loc="left")
    draw_rates(
        axes[2],
        data["rate_currents"],
        data["rates"],
        [f"Time constant {tau}" for tau in rate["time_constants"]],
    )
    axes[2].set_title("c  Firing rate rises with input once past a minimum current", loc="left")
    for ax in axes:
        ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)

    output = HERE / "figures" / "single_neuron.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=200)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
