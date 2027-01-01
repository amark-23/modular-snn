"""Draw accuracy, scaling, collector, stream and learning in figures/ from data/."""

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
BAR_GAP = 20


def read_results() -> list[dict[str, str]]:
    with open(DATA / "results.csv", newline="") as file:
        return list(csv.DictReader(file))


def legend_right(ax: Axes) -> None:
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)


def draw_accuracy(config: dict) -> Figure:
    """Accuracy by gap, when at most one group changes."""
    rows = [row for row in read_results() if row["changed_groups"] == "1"]
    styles = [(GREEN, "-", "o"), (BLUE, "--", "s"), (BROWN, ":", "D")]
    lines = [
        ("intact", groups, f"{groups} group" + "s" * (groups > 1), *style)
        for groups, style in zip(config["test_groups"], styles, strict=True)
    ]
    cut = config["loop_cut_groups"]
    lines.append(("loop_cut", cut, f"{cut} groups, loops cut", PINK, "-.", "^"))
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for condition, groups, label, color, style, marker in lines:
        own = [r for r in rows if r["condition"] == condition and int(r["groups"]) == groups]
        scores = [100 * float(row["accuracy"]) for row in own]
        gaps = [int(row["gap"]) for row in own]
        ax.plot(gaps, scores, style, marker=marker, color=color, label=label)
    ax.axhline(50, color=GREY, lw=0.9, ls=(0, (1, 3)), label="Guessing")
    longest = config["gap_range"][1]
    names = [f"{g}\n(longer)" if g > longest else str(g) for g in config["test_gaps"]]
    ax.set_xscale("log")
    ax.set_xticks(config["test_gaps"], names)
    ax.minorticks_off()
    ax.set_ylim(40, 102)
    ax.set(
        xlabel=f"Steps between patterns (up to {longest} in training)", ylabel="Correct answers (%)"
    )
    ax.set_title("Different from the previous pattern? At most one group changes", loc="left")
    legend_right(ax)
    return fig


def draw_scaling(config: dict) -> Figure:
    """Accuracy by type of pattern for 1, 4 and 8 groups."""
    rows, sizes = read_results(), config["test_groups"]
    bars = [
        ("first", "1", "First pattern", GREY, ""),
        ("same", "1", "Repeated pattern", GREEN, "//"),
        ("different", "1", "One group changed", BLUE, ".."),
        ("different", "any", "Any number changed", BROWN, "xx"),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
    for index, (column, changed, label, color, hatch) in enumerate(bars):
        for position, groups in enumerate(sizes):
            value = [
                100 * float(row[column])
                for row in rows
                if row["condition"] == "intact"
                and int(row["groups"]) == groups
                and int(row["gap"]) == BAR_GAP
                and row["changed_groups"] == changed
            ]
            if value:
                x = position + (index - 1.5) * 0.21
                ax.bar(
                    x,
                    value[0],
                    0.19,
                    color=color,
                    hatch=hatch,
                    edgecolor="white",
                    label=label if groups == max(sizes) else None,
                )
                ax.text(x, value[0] + 1, f"{value[0]:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(sizes)), [f"{size} group" + "s" * (size > 1) for size in sizes])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Correct answers (%)")
    ax.set_title(f"Copies of one trained unit, {BAR_GAP} steps between patterns", loc="left")
    legend_right(ax)
    return fig


def draw_collector(config: dict) -> Figure:
    """Repeated patterns judged correctly, by gap, for both ways to reset the collector."""
    rows, groups = read_results(), max(config["test_groups"])
    lines = [
        ("intact", "Full reset", GREEN, "-", "o"),
        ("partial_reset", "Reset by one threshold", PINK, "-.", "^"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for condition, label, color, style, marker in lines:
        own = [
            row
            for row in rows
            if row["condition"] == condition
            and int(row["groups"]) == groups
            and row["changed_groups"] == "any"
        ]
        scores = [100 * float(row["same"]) for row in own]
        gaps = [int(row["gap"]) for row in own]
        ax.plot(gaps, scores, style, marker=marker, color=color, label=label)
    ax.set_xscale("log")
    ax.set_xticks(config["test_gaps"], [str(gap) for gap in config["test_gaps"]])
    ax.minorticks_off()
    ax.set_ylim(0, 104)
    ax.set(xlabel="Steps between patterns", ylabel="Repeated patterns judged correctly (%)")
    ax.set_title(f"Reset of the collector, {groups} groups, any number may change", loc="left")
    legend_right(ax)
    return fig


def draw_stream() -> Figure:
    """Heatmaps of one unit while it follows a stream of values."""
    data = np.load(DATA / "stream.npz")
    values, starts, hidden = data["values"], data["starts"], data["hidden"]
    order = np.argsort(-hidden.argmax(axis=0) - 1000 * (hidden.max(axis=0) < 0.05))[::-1]
    parts = [
        ("Switch “on”\nSwitch “off”", data["switch"]),
        ("Hidden neurons", hidden[:, order]),
        ("“Different”", data["different"]),
    ]
    fig, axes = plt.subplots(
        3, 1, figsize=(9.5, 5), sharex=True, height_ratios=[1.3, 5, 0.8], layout="constrained"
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
        ax.set_ylabel(label, rotation=0, ha="right", va="center")
    for index, (start, value) in enumerate(zip(starts, values, strict=True)):
        if index == 0:
            answer = "first"
        else:
            answer = "same" if value == values[index - 1] else "different"
        axes[0].annotate(
            f"{'on' if value else 'off'}\n({answer})",
            (start, 1.08),
            xycoords=("data", "axes fraction"),
            ha="center",
            fontsize=9,
        )
    axes[2].set_xlabel("Time step")
    fig.colorbar(image, ax=axes, label="Chance of firing", shrink=0.8)
    return fig


def draw_learning(window: int = 50) -> Figure:
    losses = np.load(DATA / "losses.npy")
    smooth = np.convolve(losses, np.ones(window) / window, mode="valid")
    fig, ax = plt.subplots(figsize=(6.5, 3.4), layout="constrained")
    ax.plot(window + np.arange(len(smooth)), smooth, color=GREEN)
    ax.set_ylim(bottom=0)
    ax.set(xlabel="Training update", ylabel=f"Loss (mean of {window} updates)")
    ax.set_title("Loss of the comparator, one group", loc="left")
    return fig


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    needed = ("results.csv", "stream.npz", "losses.npy")
    missing = [name for name in needed if not (DATA / name).exists()]
    if not missing and all(row["condition"] != "partial_reset" for row in read_results()):
        raise SystemExit("results.csv comes from an older version. Run evaluate.py again.")
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} in {DATA}. Run train.py, then evaluate.py.")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    FIGURES.mkdir(exist_ok=True)
    figures = {
        "accuracy": draw_accuracy(config),
        "scaling": draw_scaling(config),
        "collector": draw_collector(config),
        "stream": draw_stream(),
        "learning": draw_learning(),
    }
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.png", dpi=180)
        print(f"Saved {FIGURES / name}.png")


if __name__ == "__main__":
    main()
