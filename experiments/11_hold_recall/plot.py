"""Draw accuracy, hold and stream in figures/ from data/."""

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
BLACK, ORANGE = "#222222", "#FF8A3D"


def legend_right(ax: Axes) -> None:
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)


def draw_accuracy(config: dict) -> Figure:
    """Accuracy by gap, one panel per instruction."""
    with open(DATA / "results.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    controls = config["control_groups"]
    styles = [(GREEN, "-", "o"), (BLUE, "--", "s"), (BROWN, ":", "D")]
    lines = [
        ("instructed", groups, f"{groups} group" + "s" * (groups > 1), *style)
        for groups, style in zip(config["test_groups"], styles, strict=True)
    ]
    lines.append(("always_store", controls, f"Hold ignored, {controls} groups", PINK, "-.", "^"))
    panels = [
        ("store", "Store: same as the last?"),
        ("hold", "Hold: same as the kept one?"),
        ("recall_patterns", "Recall: whole pattern correct"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True, layout="constrained")
    for ax, (column, title) in zip(axes, panels, strict=True):
        for condition, groups, label, color, style, marker in lines:
            own = [
                row
                for row in rows
                if row["condition"] == condition and int(row["groups"]) == groups
            ]
            scores = [100 * float(row[column]) for row in own]
            gaps = [int(row["gap"]) for row in own]
            ax.plot(gaps, scores, style, marker=marker, color=color, label=label)
        ax.set_xscale("log")
        ax.set_xticks(config["test_gaps"], [str(gap) for gap in config["test_gaps"]])
        ax.minorticks_off()
        ax.set_ylim(0, 103)
        ax.set_xlabel("Steps between patterns")
        ax.set_title(title, loc="left", fontsize=10.5)
    axes[0].set_ylabel("Correct (%)")
    legend_right(axes[2])
    return fig


def draw_hold(config: dict) -> Figure:
    """Accuracy by position in a hold."""
    data = np.load(DATA / "positions.npz")
    numbers = 1 + np.arange(len(data["instructed"]))
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.plot(numbers, 100 * data["instructed"], "-o", color=GREEN, label="Gate closed by hold")
    ax.plot(numbers, 100 * data["always_store"], "-.^", color=PINK, label="Hold ignored")
    ax.axhline(50, color=GREY, lw=0.9, ls=(0, (1, 3)), label="Guessing")
    ax.set_xticks(numbers)
    ax.set_ylim(0, 103)
    ax.set(xlabel="Pattern during the hold", ylabel="Correct answers (%)")
    ax.set_title(
        f"One kept pattern, several tests, {config['control_groups']} groups, "
        f"{config['position_gap']} steps apart",
        loc="left",
    )
    legend_right(ax)
    return fig


def draw_stream() -> Figure:
    """Heatmaps of the network while it stores, holds and recalls four-digit patterns."""
    data = np.load(DATA / "stream.npz")
    bits, held, recalled = data["bits"], data["held"], data["recalled"]
    groups = held.shape[1]
    parts = [
        ("Store gate open\nRecall gate open", bits[:, [1, 2]]),
        (f"Memory\n(1 to {groups}, “on”)", held[:, :, 0]),
        ("“Different”", data["different"]),
        (f"Recalled\n(1 to {groups}, “on”)", recalled[:, :, 0]),
    ]
    fig, axes = plt.subplots(
        4, 1, figsize=(12, 5.6), sharex=True, height_ratios=[2, 4, 1, 4], layout="constrained"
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
        for start in data["pattern_starts"]:
            ax.axvline(start, color="white", lw=1, ls=":")
        for start in data["cue_starts"]:
            ax.axvline(start, color=ORANGE, lw=2)
        ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha="right", va="center", linespacing=1.6)
    names = {0: "same", 1: "different", -1: "not scored"}
    texts = [names[int(answer)] for answer in data["answers"]]
    texts[0] = "first"
    labels = [
        (start, f"{pattern}\n{text}", BLACK)
        for start, pattern, text in zip(
            data["pattern_starts"], data["patterns"], texts, strict=True
        )
    ]
    labels += [
        (start, f"CUE\n{name}", "#B34700")
        for start, name in zip(data["cue_starts"], data["instructions"], strict=True)
    ]
    for start, text, color in labels:
        axes[0].annotate(
            text,
            (start, 1.1),
            xycoords=("data", "axes fraction"),
            ha="center",
            fontsize=8,
            color=color,
        )
    axes[-1].set_xlabel("Time step")
    fig.colorbar(image, ax=axes, label="Chance of firing", shrink=0.8)
    return fig


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    needed = ("results.csv", "positions.npz", "stream.npz")
    missing = [name for name in needed if not (DATA / name).exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} in {DATA}. Run evaluate.py first.")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    FIGURES.mkdir(exist_ok=True)
    figures = {
        "accuracy": draw_accuracy(config),
        "hold": draw_hold(config),
        "stream": draw_stream(),
    }
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.png", dpi=180)
        print(f"Saved {FIGURES / name}.png")


if __name__ == "__main__":
    main()
