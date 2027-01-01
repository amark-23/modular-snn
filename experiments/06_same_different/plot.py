"""Draw comparison, scaling, comparator and learning in figures/ from data/."""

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
LINES = [
    ("modular", "held_out", "Modular, new patterns", GREEN, "-", "o"),
    ("ordinary", "trained", "Ordinary, trained patterns", BROWN, ":", "D"),
    ("ordinary", "held_out", "Ordinary, new patterns", BLUE, "--", "s"),
    ("loop_cut", "all", "Modular, loops cut", PINK, "-.", "^"),
]


def read_results() -> list[dict[str, str]]:
    with open(DATA / "results.csv", newline="") as file:
        return list(csv.DictReader(file))


def legend_right(ax: Axes) -> None:
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)


def draw_comparison(config: dict) -> Figure:
    """Both networks on 4 groups, when the patterns differ in a single group or not at all."""
    rows, groups = read_results(), config["ordinary"]["groups"]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for network, first, label, color, style, marker in LINES:
        own = [
            row
            for row in rows
            if row["network"] == network
            and row["first_patterns"] == first
            and int(row["groups"]) == groups
            and row["changed_groups"] == "1"
        ]
        if own:
            waits = [int(row["wait"]) for row in own]
            scores = [100 * float(row["accuracy"]) for row in own]
            ax.plot(waits, scores, style, marker=marker, color=color, label=label)
    ax.axhline(50, color=GREY, lw=0.9, ls=(0, (1, 3)), label="Guessing")
    ax.set_xscale("log")
    ax.set_xticks(config["test_waits"], [str(wait) for wait in config["test_waits"]])
    ax.minorticks_off()
    ax.set_ylim(40, 102)
    ax.set(xlabel="Wait between the patterns (time steps)", ylabel="Correct answers (%)")
    ax.set_title(f"Same or different, {groups} groups, at most one changed", loc="left")
    legend_right(ax)
    return fig


def draw_scaling(config: dict) -> Figure:
    """Accuracy of the modular network for 1, 4 and 8 groups, by type of trial."""
    rows, sizes, wait = read_results(), config["test_groups"], 80
    bars = [
        ("accuracy_same", "1", "Same pattern", GREEN, ""),
        ("accuracy_different", "1", "One group changed", BLUE, "//"),
        ("accuracy_different", "any", "Any number changed", BROWN, ".."),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    for index, (column, changed, label, color, hatch) in enumerate(bars):
        for position, groups in enumerate(sizes):
            value = [
                100 * float(row[column])
                for row in rows
                if row["network"] == "modular"
                and row["first_patterns"] == "all"
                and int(row["groups"]) == groups
                and int(row["wait"]) == wait
                and row["changed_groups"] == changed
            ]
            if value:
                x = position + (index - 1) * 0.26
                ax.bar(
                    x,
                    value[0],
                    0.24,
                    color=color,
                    hatch=hatch,
                    edgecolor="white",
                    label=label if groups == max(sizes) else None,
                )
                ax.text(x, value[0] + 1, f"{value[0]:.1f}", ha="center", fontsize=9)
    ax.axhline(50, color=GREY, lw=0.9, ls=(0, (1, 3)), label="Guessing")
    ax.set_xticks(range(len(sizes)), [f"{size} group" + "s" * (size > 1) for size in sizes])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Correct answers (%)")
    ax.set_title(f"Copies of one trained unit, wait {wait}", loc="left")
    legend_right(ax)
    return fig


def draw_comparator() -> Figure:
    """Heatmaps of one unit around the compare signal, for each of the four cases."""
    data = np.load(DATA / "activity.npz")
    signal, cases, hidden = int(data["signal_step"]), data["cases"], data["hidden"]
    steps = len(hidden)
    after = hidden[signal : signal + 10].mean(axis=0)
    order = np.lexsort((-after[3], -(after[2] - after[3]).round(1)))
    parts = [
        ("switch", "Switch", data["switch"]),
        ("hidden", "Hidden neurons", hidden[:, :, order]),
        ("different", "“Different”", data["different"]),
    ]
    fig, axes = plt.subplots(
        3,
        len(cases),
        figsize=(9.5, 5),
        sharex=True,
        height_ratios=[1, 6, 1],
        layout="constrained",
    )
    words = {0: "off", 1: "on"}
    for column, (first, second) in enumerate(cases):
        answer = "same" if first == second else "different"
        axes[0, column].set_title(f"{words[first]}, then {words[second]}\n({answer})", fontsize=10)
        for row, (_, label, rates) in enumerate(parts):
            ax = axes[row, column]
            image = ax.imshow(
                rates[:, column].T,
                aspect="auto",
                cmap="viridis",
                vmin=0,
                vmax=1,
                interpolation="nearest",
                extent=(-signal, steps - signal, rates.shape[2], 0),
            )
            ax.axvline(0, color="white", lw=1, ls=":")
            ax.set_yticks([])
            if column == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center")
        axes[2, column].set_xlabel("Steps after signal")
    fig.colorbar(image, ax=axes, label="Chance of firing", shrink=0.8)
    return fig


def draw_learning(window: int = 50) -> Figure:
    """Loss of each network that was trained."""
    names = [name for name in ("modular", "ordinary") if (DATA / name / "losses.npz").exists()]
    fig, axes = plt.subplots(
        1,
        len(names),
        figsize=(4.5 * len(names), 3.4),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    titles = {"modular": "Comparator, one group", "ordinary": "Ordinary network, whole task"}
    for ax, name in zip(axes[0], names, strict=True):
        losses, start = np.load(DATA / name / "losses.npz"), 0
        for index, stage in enumerate(losses.files):
            values = losses[stage]
            smooth = np.convolve(values, np.ones(window) / window, mode="valid")
            ax.plot(start + window + np.arange(len(smooth)), smooth, color=GREEN)
            if index:
                ax.axvline(start, color=GREY, lw=0.8, ls=":")
            start += len(values)
        ax.set_title(titles[name], loc="left")
        ax.set_xlabel("Training update")
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].set_ylabel(f"Loss (mean of {window} updates)")
    return fig


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    missing = [name for name in ("results.csv", "activity.npz") if not (DATA / name).exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} in {DATA}. Run train.py, then evaluate.py.")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    FIGURES.mkdir(exist_ok=True)
    figures = {
        "comparison": draw_comparison(config),
        "scaling": draw_scaling(config),
        "comparator": draw_comparator(),
        "learning": draw_learning(),
    }
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.png", dpi=180)
        print(f"Saved {FIGURES / name}.png")


if __name__ == "__main__":
    main()
