"""Draw calibration, accuracy, after_change and stream in figures/ from data/."""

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
RULES = {"one_back": "one back", "two_back": "two back"}


def legend_right(ax: Axes) -> None:
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)


def draw_accuracy(config: dict) -> Figure:
    """Accuracy by gap, one panel per rule."""
    with open(DATA / "results.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    controls = config["control_groups"]
    styles = [(GREEN, "-", "o"), (BLUE, "--", "s"), (BROWN, ":", "D")]
    lines = [
        ("cued", groups, f"With cues, {groups} group" + "s" * (groups > 1), *style)
        for groups, style in zip(config["test_groups"], styles, strict=True)
    ]
    lines += [
        ("experiment_08", controls, f"Experiment 08, {controls} groups", BLACK, "-", "v"),
        ("rule_cut", controls, f"Memory of the rule cut, {controls} groups", PINK, "-.", "^"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, (rule, title) in zip(axes, RULES.items(), strict=True):
        for condition, groups, label, color, style, marker in lines:
            own = [
                row
                for row in rows
                if (row["condition"], int(row["groups"]), row["rule"]) == (condition, groups, rule)
            ]
            scores = [100 * float(row["accuracy"]) for row in own]
            gaps = [int(row["gap"]) for row in own]
            ax.plot(gaps, scores, style, marker=marker, color=color, label=label)
        ax.axhline(50, color=GREY, lw=0.9, ls=(0, (1, 3)), label="Guessing")
        ax.set_xscale("log")
        ax.set_xticks(config["test_gaps"], [str(gap) for gap in config["test_gaps"]])
        ax.minorticks_off()
        ax.set_ylim(0, 103)
        ax.set_xlabel("Steps between patterns")
        ax.set_title(f"Cue says {title}", loc="left")
    axes[0].set_ylabel("Correct answers (%)")
    legend_right(axes[1])
    return fig


def draw_after_change(config: dict) -> Figure:
    """Accuracy by position after the cue that changes the rule."""
    data = np.load(DATA / "positions.npz")
    numbers = 1 + np.arange(config["patterns_per_block"])
    styles = {"one_back": (GREEN, "-", "o"), "two_back": (BLUE, "--", "s")}
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for rule, (color, style, marker) in styles.items():
        scores = 100 * data[f"cued_{rule}"]
        ax.plot(numbers, scores, style, marker=marker, color=color, label=f"Now {RULES[rule]}")
    lowest = 100 * min(np.nanmin(data[f"cued_{rule}"]) for rule in styles)
    ax.set_ylim(min(90, lowest - 3), 101)
    ax.set_xticks(numbers)
    ax.set(xlabel="Pattern after the change of rule", ylabel="Correct answers (%)")
    ax.set_title(
        f"After the rule changes, {config['control_groups']} groups, "
        f"{config['position_gap']} steps between patterns",
        loc="left",
    )
    legend_right(ax)
    return fig


def draw_stream() -> Figure:
    """Heatmaps of the network for one group while the rule changes twice."""
    data = np.load(DATA / "stream.npz")
    parts = [
        ("Rule: two back\nRule: one back", data["rule"]),
        ("Rule changed", data["changed"]),
        ("Turn of copy 1\nTurn of copy 2", data["turns"]),
        ("Copy 1 holds “on”\nCopy 1 holds “off”", data["held"][:, 0]),
        ("Copy 2 holds “on”\nCopy 2 holds “off”", data["held"][:, 1]),
        ("“Different”", data["different"]),
    ]
    fig, axes = plt.subplots(
        6, 1, figsize=(12, 6), sharex=True, height_ratios=[2, 1, 2, 2, 2, 1], layout="constrained"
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
        ax.set_ylabel(label, rotation=0, ha="right", va="center", linespacing=1.7)
    names = {0: "same", 1: "different", -1: "not scored"}
    labels = [
        (start, f"{'on' if value else 'off'}\n{names[int(answer)]}", BLACK)
        for start, value, answer in zip(
            data["pattern_starts"], data["values"], data["answers"], strict=True
        )
    ]
    labels[0] = (labels[0][0], labels[0][1].replace("same", "first"), BLACK)
    labels += [
        (start, f"CUE\n{'two' if rule else 'one'} back", "#B34700")
        for start, rule in zip(data["cue_starts"], data["rules"], strict=True)
    ]
    for start, text, color in labels:
        axes[0].annotate(
            text,
            (start, 1.1),
            xycoords=("data", "axes fraction"),
            ha="center",
            fontsize=7.5,
            color=color,
        )
    axes[-1].set_xlabel("Time step")
    fig.colorbar(image, ax=axes, label="Chance of firing", shrink=0.8)
    return fig


def draw_calibration() -> Figure:
    """Events after which the turn is right, by the number of wires that a change drives."""
    with open(DATA / "calibration.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    chosen = yaml.safe_load((DATA / "calibration.yaml").read_text())["change_wires"]
    lines = [
        ("changed_cue", "Cue changes the rule: move", PINK, "-", "o"),
        ("repeated_cue", "Cue repeats the rule: stay", BROWN, ":", "D"),
        ("two_back", "Pattern, two back: move", BLUE, "--", "s"),
        ("one_back", "Pattern, one back: stay", GREEN, "-.", "^"),
    ]
    wires = [int(row["change_wires"]) for row in rows]
    fig, ax = plt.subplots(figsize=(8.5, 3.8), layout="constrained")
    for name, label, color, style, marker in lines:
        scores = [100 * float(row[name]) for row in rows]
        ax.plot(wires, scores, style, marker=marker, color=color, label=label)
    ax.axvline(chosen, color=GREY, lw=0.9, ls=(0, (1, 3)), label="Chosen")
    ax.set_xticks(wires)
    ax.set_ylim(0, 103)
    ax.set(xlabel="Wires driven by a change of rule", ylabel="Events handled correctly (%)")
    ax.set_title("Does the turn move exactly when it should?", loc="left")
    legend_right(ax)
    return fig


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    needed = ("calibration.csv", "calibration.yaml", "results.csv", "positions.npz", "stream.npz")
    missing = [name for name in needed if not (DATA / name).exists()]
    if missing:
        raise SystemExit(
            f"Missing {', '.join(missing)} in {DATA}. Run calibrate.py, then evaluate.py."
        )
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    FIGURES.mkdir(exist_ok=True)
    figures = {
        "calibration": draw_calibration(),
        "accuracy": draw_accuracy(config),
        "after_change": draw_after_change(config),
        "stream": draw_stream(),
    }
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.png", dpi=180)
        print(f"Saved {FIGURES / name}.png")


if __name__ == "__main__":
    main()
