"""Draw accuracy, speed, stream and learning in figures/ from data/."""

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
GREEN, BLUE, PINK, BROWN, GREY = "#117A5B", "#0072B2", "#B3307A", "#8A5A00", "#6B6B6B"


def legend_right(ax: Axes) -> None:
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)


def draw_accuracy(config: dict) -> Figure:
    with open(DATA / "results.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    for condition, label, color, style, marker in (
        ("intact", "New switch", GREEN, "-", "o"),
        ("loop_cut", "Loop cut", PINK, "-.", "^"),
    ):
        scores = [100 * float(row["accuracy"]) for row in rows if row["condition"] == condition]
        ax.plot(config["test_gaps"], scores, style, marker=marker, color=color, label=label)
    longest = max(config["longest_gaps"])
    gaps = config["test_gaps"]
    ax.set_xscale("log")
    ax.set_xticks(gaps, [f"{g}\n(not trained on)" if g > longest else str(g) for g in gaps])
    ax.minorticks_off()
    ax.set_ylim(0, 104)
    ax.set(xlabel="Steps between values", ylabel="Steps with the correct value (%)")
    ax.set_title(f"Following a stream of {config['test_values_per_trial']} values", loc="left")
    legend_right(ax)
    return fig


def draw_speed(config: dict) -> Figure:
    """How soon a new value can be read from the outputs."""
    data = np.load(DATA / "speed.npz")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for name, label, color, style in (
        ("first", "New switch, first value", GREEN, "-"),
        ("changed", "New switch, value changes", BLUE, "--"),
        ("unchanged", "New switch, value repeats", BROWN, ":"),
        ("old", "Switch of experiment 05, “on”", PINK, "-."),
    ):
        if name in data.files:
            ax.plot(100 * data[name], style, color=color, label=label, lw=1.8)
    ax.axvline(config["settle_steps"], color=GREY, lw=0.9, ls=(0, (1, 3)), label="Scored from here")
    ax.set_ylim(-3, 104)
    ax.set(xlabel="Steps after the value arrives", ylabel="Trials with the value shown (%)")
    ax.set_title("How soon the switch shows a value", loc="left")
    legend_right(ax)
    return fig


def draw_stream() -> Figure:
    """Heatmaps of the outputs and the store neurons during one stream of values."""
    data = np.load(DATA / "stream.npz")
    store, outputs, values, starts = (data[k] for k in ("store", "outputs", "values", "starts"))
    gap = starts[1] - starts[0]
    late = [store[start + gap // 2 : start + gap].mean(axis=0) for start in starts]
    on = np.mean([rate for rate, value in zip(late, values, strict=True) if value], axis=0)
    off = np.mean([rate for rate, value in zip(late, values, strict=True) if not value], axis=0)
    order = np.argsort(off - on)
    fig, axes = plt.subplots(
        2, 1, figsize=(9, 5), sharex=True, height_ratios=[1, 5], layout="constrained"
    )
    for ax, rates in zip(axes, (outputs, store[:, order]), strict=True):
        image = ax.imshow(
            rates.T,
            aspect="auto",
            cmap="viridis",
            vmin=0,
            vmax=1,
            interpolation="nearest",
            extent=(0, len(rates), rates.shape[1], 0),
        )
        for start in starts:
            ax.axvline(start, color="white", lw=1, ls=":")
    for start, value in zip(starts, values, strict=True):
        axes[0].annotate(
            "on" if value else "off",
            (start, 1.06),
            xycoords=("data", "axes fraction"),
            ha="center",
        )
    axes[0].set_title("Values as they arrive", loc="left", pad=22)
    axes[0].set_yticks([0.5, 1.5], ["Output “on”", "Output “off”"])
    axes[1].set_yticks([])
    axes[1].set_ylabel("Store neurons")
    axes[1].set_xlabel("Time step")
    fig.colorbar(image, ax=axes, label="Chance of firing", shrink=0.8)
    return fig


def draw_learning(window: int = 50) -> Figure:
    losses, start = np.load(DATA / "losses.npz"), 0
    fig, ax = plt.subplots(figsize=(7.5, 3.5), layout="constrained")
    for index, stage in enumerate(losses.files):
        values = losses[stage]
        smooth = np.convolve(values, np.ones(window) / window, mode="valid")
        ax.plot(start + window + np.arange(len(smooth)), smooth, color=GREEN)
        if index:
            ax.axvline(start, color=GREY, lw=0.8, ls=":")
        ax.text(
            start + len(values) / 2,
            1.02,
            stage.removeprefix("gap_"),
            transform=ax.get_xaxis_transform(),
            ha="center",
            fontsize=9,
        )
        start += len(values)
    ax.set_ylim(bottom=0)
    ax.set(xlabel="Training update", ylabel=f"Loss (mean of {window} updates)")
    ax.set_title("Loss by longest gap", loc="left", pad=20)
    return fig


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    needed = ("results.csv", "speed.npz", "stream.npz", "losses.npz")
    missing = [name for name in needed if not (DATA / name).exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} in {DATA}. Run train.py, then evaluate.py.")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    FIGURES.mkdir(exist_ok=True)
    figures = {
        "accuracy": draw_accuracy(config),
        "speed": draw_speed(config),
        "stream": draw_stream(),
        "learning": draw_learning(),
    }
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.png", dpi=180)
        print(f"Saved {FIGURES / name}.png")


if __name__ == "__main__":
    main()
