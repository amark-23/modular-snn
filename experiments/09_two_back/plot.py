"""Draw accuracy, positions, stream and learning in figures/ from data/."""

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
BLACK = "#222222"
BACK = 2


def legend_right(ax: Axes) -> None:
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)


def draw_accuracy(config: dict) -> Figure:
    with open(DATA / "results.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    controls = config["control_groups"]
    styles = [(GREEN, "-", "o"), (BLUE, "--", "s"), (BROWN, ":", "D")]
    lines = [
        ("two_back", groups, f"Taking turns, {groups} group" + "s" * (groups > 1), *style)
        for groups, style in zip(config["test_groups"], styles, strict=True)
    ]
    lines += [
        ("one_back", controls, f"Experiment 08, {controls} groups", BLACK, "-", "v"),
        ("loop_cut", controls, f"Turn-taker's loop cut, {controls} groups", PINK, "-.", "^"),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
    for condition, groups, label, color, style, marker in lines:
        own = [r for r in rows if r["condition"] == condition and int(r["groups"]) == groups]
        scores = [100 * float(row["accuracy"]) for row in own]
        gaps = [int(row["gap"]) for row in own]
        ax.plot(gaps, scores, style, marker=marker, color=color, label=label)
    ax.axhline(50, color=GREY, lw=0.9, ls=(0, (1, 3)), label="Guessing")
    ax.set_xscale("log")
    ax.set_xticks(config["test_gaps"], [str(gap) for gap in config["test_gaps"]])
    ax.minorticks_off()
    ax.set_ylim(40, 102)
    ax.set(xlabel="Steps between patterns", ylabel="Correct answers (%)")
    ax.set_title("Different from two patterns ago? At most one group changes", loc="left")
    legend_right(ax)
    return fig


def draw_positions(config: dict) -> Figure:
    """Whether mistakes build up along the stream."""
    data = np.load(DATA / "positions.npz")
    numbers = 1 + np.arange(len(data["answers"]))
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.plot(numbers, 100 * data["turns"], "--s", color=BLUE, label="Correct copy listens")
    ax.plot(
        numbers,
        100 * data["answers"],
        "-o",
        color=GREEN,
        label=f"Correct answer, {config['control_groups']} groups",
    )
    lowest = 100 * min(data["turns"].min(), data["answers"].min())
    ax.set_ylim(min(90, lowest - 3), 101)
    ax.set_xticks(numbers)
    ax.set(xlabel="Position of the pattern in the stream", ylabel="Trials (%)")
    ax.set_title(f"Along the stream, {config['position_gap']} steps between patterns", loc="left")
    legend_right(ax)
    return fig


def draw_stream() -> Figure:
    """Heatmaps of the network for one group while it follows a stream of values."""
    data = np.load(DATA / "stream.npz")
    values, starts = data["values"], data["starts"]
    parts = [
        ("Turn of copy 1\nTurn of copy 2", data["turns"]),
        ("Copy 1 holds “on”\nCopy 1 holds “off”", data["held"][:, 0]),
        ("Copy 2 holds “on”\nCopy 2 holds “off”", data["held"][:, 1]),
        ("“Different”", data["different"]),
    ]
    fig, axes = plt.subplots(
        4, 1, figsize=(10, 4.6), sharex=True, height_ratios=[2, 2, 2, 1], layout="constrained"
    )
    for ax, (label, rates) in zip(axes, parts, strict=True):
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
        ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha="right", va="center", linespacing=1.9)
    for index, (start, value) in enumerate(zip(starts, values, strict=True)):
        if index < BACK:
            answer = "nothing yet"
        else:
            answer = "same" if value == values[index - BACK] else "different"
        axes[0].annotate(
            f"{'on' if value else 'off'}\n({answer})",
            (start, 1.1),
            xycoords=("data", "axes fraction"),
            ha="center",
            fontsize=8,
        )
    axes[-1].set_xlabel("Time step")
    fig.colorbar(image, ax=axes, label="Chance of firing", shrink=0.8)
    return fig


def draw_learning(window: int = 50) -> Figure:
    losses = np.load(DATA / "losses.npz")
    fig, ax = plt.subplots(figsize=(8.5, 3.6), layout="constrained")
    start = 0
    for number, name in enumerate(losses.files, start=1):
        own = losses[name]
        smooth = np.convolve(own, np.ones(window) / window, mode="valid")
        ax.plot(start + window + np.arange(len(smooth)), smooth, color=GREEN)
        ax.annotate(
            str(number),
            (start + len(own) / 2, 1.02),
            xycoords=("data", "axes fraction"),
            ha="center",
            fontsize=9,
        )
        start += len(own)
        if number < len(losses.files):
            ax.axvline(start, color=GREY, lw=0.9, ls=(0, (1, 3)))
    ax.set_ylim(bottom=0)
    ax.set(xlabel="Training update", ylabel=f"Loss (mean of {window} updates)")
    ax.set_title("Loss of the turn-taker, by stage", loc="left", pad=20)
    return fig


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    needed = ("results.csv", "positions.npz", "stream.npz", "losses.npz")
    missing = [name for name in needed if not (DATA / name).exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} in {DATA}. Run train.py, then evaluate.py.")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    FIGURES.mkdir(exist_ok=True)
    figures = {
        "accuracy": draw_accuracy(config),
        "positions": draw_positions(config),
        "stream": draw_stream(),
        "learning": draw_learning(),
    }
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.png", dpi=180)
        print(f"Saved {FIGURES / name}.png")


if __name__ == "__main__":
    main()
