"""Draw figures/accuracy.png, figures/learning.png and figures/trials.png from data/."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.axes import Axes
from matplotlib.figure import Figure

HERE = Path(__file__).parent
DATA = HERE / "data"
FIGURES = HERE / "figures"
COLORS = ["#0072B2", "#D55E00", "#117A5B"]
STYLES = ["-", "--", "-."]
MARKERS = ["o", "s", "^"]
GREY = "#6B6B6B"


def read_csv(name: str) -> list[dict[str, float]]:
    with open(DATA / name, newline="") as file:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]


def legend_right(ax: Axes) -> None:
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)


def draw_accuracy(config: dict) -> Figure:
    results, count_only = read_csv("results.csv"), read_csv("count_only.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    for i, tau in enumerate(config["time_constants"]):
        rows = [row for row in results if row["time_constant"] == tau]
        ax.plot(
            [row["gap"] for row in rows],
            [100 * row["accuracy"] for row in rows],
            STYLES[i],
            marker=MARKERS[i],
            color=COLORS[i],
            label=f"Time constant {tau}",
        )
    ax.plot(
        [row["gap"] for row in count_only],
        [100 * row["accuracy"] for row in count_only],
        ":",
        marker="x",
        color=GREY,
        label="Spike counts only",
    )
    ax.set_xscale("log")
    ax.set_xticks(config["gaps"], [str(gap) for gap in config["gaps"]])
    ax.minorticks_off()
    ax.set_ylim(45, 102)
    ax.set(xlabel="Gap between bursts (time steps)", ylabel="Accuracy on new trials (%)")
    ax.set_title("Order judgement by gap and time constant", loc="left")
    legend_right(ax)
    return fig


def draw_learning(config: dict, window: int = 50) -> Figure:
    losses = np.load(DATA / "losses.npz")
    gaps = config["gaps"]
    fig, axes = plt.subplots(1, len(gaps), figsize=(8.5, 3), sharey=True, layout="constrained")
    for ax, gap in zip(axes, gaps, strict=True):
        for i, tau in enumerate(config["time_constants"]):
            smooth = np.convolve(
                losses[f"tau{tau}_gap{gap}"], np.ones(window) / window, mode="valid"
            )
            steps = np.arange(window, window + len(smooth))
            ax.plot(steps, smooth, STYLES[i], color=COLORS[i], label=f"Time constant {tau}")
        ax.axhline(np.log(2), color=GREY, lw=0.9, ls=":", label="Guessing")
        ax.set_title(f"Gap {gap}", loc="left")
        ax.set_xlabel("Training update")
        ax.set_ylim(0, 1.5)
    axes[0].set_ylabel(f"Loss (mean of {window} updates)")
    legend_right(axes[-1])
    return fig


def draw_trials(config: dict) -> Figure:
    data = np.load(DATA / "examples.npz")
    start = config["lead_steps"]
    inputs, membranes, outputs = (data[key][start:] for key in ("inputs", "membrane", "spikes"))
    half = inputs.shape[2] // 2
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(8.5, 5),
        sharex=True,
        sharey="row",
        height_ratios=[1, 1.2],
        layout="constrained",
    )
    for trial, title in enumerate(["Trial where A comes first", "Trial where B comes first"]):
        raster, membrane = axes[:, trial]
        times, channels = np.nonzero(inputs[:, trial])
        for group, in_group in enumerate([channels < half, channels >= half]):
            raster.plot(
                times[in_group], channels[in_group], "|", color=COLORS[group], ms=4, mew=1.4
            )
        raster.set_yticks([half / 2, 1.5 * half], ["Group A", "Group B"])
        raster.set_title(title, loc="left")
        for neuron, answer in enumerate("AB"):
            spikes = np.flatnonzero(outputs[:, trial, neuron])
            membrane.plot(
                membranes[:, trial, neuron],
                STYLES[neuron],
                color=COLORS[neuron],
                label=f"Neuron for “{answer} first”",
            )
            membrane.plot(
                spikes, np.full(len(spikes), 2 + neuron), "|", color=COLORS[neuron], ms=8, mew=1.6
            )
        membrane.axhline(1, color=GREY, lw=0.9, ls=":", label="Threshold")
        membrane.set_xlabel("Steps after the lead-in")
    axes[0, 0].invert_yaxis()
    axes[1, 0].set_ylabel("Membrane potential")
    legend_right(axes[1, 1])
    return fig


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    FIGURES.mkdir(exist_ok=True)
    figures = {
        "accuracy": draw_accuracy(config),
        "learning": draw_learning(config),
        "trials": draw_trials(config),
    }
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.png", dpi=180)
        print(f"Saved {FIGURES / name}.png")


if __name__ == "__main__":
    main()
