"""Draw calibration, ears, tolerance and stream in figures/ from data/."""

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
GREEN, BLUE, PINK, GREY = "#117A5B", "#0072B2", "#B3307A", "#6B6B6B"
BLACK, ORANGE = "#222222", "#FF8A3D"


def read_rows(name: str) -> list[dict[str, str]]:
    with open(DATA / name, newline="") as file:
        return list(csv.DictReader(file))


def legend_right(ax: Axes) -> None:
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)


def draw_calibration() -> Figure:
    rows = read_rows("calibration.csv")
    chosen = yaml.safe_load((DATA / "calibration.yaml").read_text())["fan_out"]
    lines = [
        ("stored", "Digit stored", GREEN, "-", "o"),
        ("same_quiet", "Same digit: quiet", BLUE, "--", "s"),
        ("different_found", "Different digit: found", PINK, "-.", "^"),
    ]
    wires = [int(row["fan_out"]) for row in rows]
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for name, label, color, style, marker in lines:
        scores = [100 * float(row[name]) for row in rows]
        ax.plot(wires, scores, style, marker=marker, color=color, label=label)
    ax.axvline(chosen, color=GREY, lw=0.9, ls=(0, (1, 3)), label="Chosen")
    ax.set_xticks(wires)
    ax.set_ylim(0, 103)
    ax.set(xlabel="Wires driven by one line of the port", ylabel="Single digits correct (%)")
    ax.set_title("Matching the port to the switches", loc="left")
    legend_right(ax)
    return fig


def draw_ears(config: dict) -> Figure:
    """The same central system with different ears, and with a strict counter."""
    columns = [
        ("store", "Store"),
        ("hold", "Hold"),
        ("recall_digits", "Recall,\nsingle digits"),
        ("recall_words", "Recall,\nword recognized"),
    ]
    styles = [
        (f"Ear A, different from {config['at_least']} digits on", GREEN, ""),
        (f"Ear B, different from {config['at_least']} digits on", BLUE, "//"),
        ("Ear A, different from 1 digit on", PINK, ".."),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 4), layout="constrained")
    for index, (row, (label, color, hatch)) in enumerate(
        zip(read_rows("results.csv"), styles, strict=True)
    ):
        for position, (name, _) in enumerate(columns):
            value, x = 100 * float(row[name]), position + (index - 1) * 0.27
            ax.bar(
                x,
                value,
                0.25,
                color=color,
                hatch=hatch,
                edgecolor="white",
                label=label if position == 0 else None,
            )
            ax.text(x, value + 1, f"{value:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(columns)), [title for _, title in columns])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Correct (%)")
    ax.set_title("One central system, two ears that use different codes", loc="left")
    legend_right(ax)
    return fig


def draw_tolerance(config: dict) -> Figure:
    rows = read_rows("tolerance.csv")
    differing = [int(row["differing"]) for row in rows]
    fig, ax = plt.subplots(figsize=(8.5, 3.8), layout="constrained")
    lines = [
        ("counting", f"Different from {config['at_least']} digits on", GREEN, "-", "o"),
        ("strict", "Different from 1 digit on", PINK, "-.", "^"),
    ]
    for name, label, color, style, marker in lines:
        scores = [100 * float(row[name]) for row in rows]
        ax.plot(differing, scores, style, marker=marker, color=color, label=label)
    ax.axvline(config["at_least"], color=GREY, lw=0.9, ls=(0, (1, 3)), label="Set limit")
    ax.set_ylim(-3, 103)
    ax.set(
        xlabel=f"Digits in which two codes differ, of {config['port']['digits']}",
        ylabel="Called different (%)",
    )
    ax.set_title("How alike must two codes be?", loc="left")
    legend_right(ax)
    return fig


def draw_stream() -> Figure:
    """One trial: what the ear sends, what is kept, the answer, and what is sent out."""
    data = np.load(DATA / "stream.npz")
    parts = [
        ("Port in\n(64 “on” lines)", data["received"]),
        ("Memory\n(64 digits, “on”)", data["held"].reshape(len(data["held"]), -1)),
        ("“Different”", data["different"]),
        ("Port out\n(64 “on” lines)", data["sent"]),
    ]
    fig, axes = plt.subplots(
        4, 1, figsize=(11, 6.4), sharex=True, height_ratios=[4, 4, 0.7, 4], layout="constrained"
    )
    for ax, (label, spikes) in zip(axes, parts, strict=True):
        ax.imshow(
            spikes.T,
            aspect="auto",
            cmap="viridis",
            vmin=0,
            vmax=1,
            interpolation="nearest",
            extent=(0, len(spikes), spikes.shape[1], 0),
        )
        for start in data["item_starts"]:
            ax.axvline(start, color="white", lw=1, ls=":")
        for start in data["cue_starts"]:
            ax.axvline(start, color=ORANGE, lw=2)
        ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha="right", va="center", linespacing=1.5)
    names = {0: "same", 1: "different", -1: "not scored"}
    texts = [names[int(answer)] for answer in data["answers"]]
    texts[0] = "first"
    labels = [
        (start, f"word {'ABC'[word]}\n{text}", BLACK)
        for start, word, text in zip(data["item_starts"], data["words"], texts, strict=True)
    ]
    labels += [
        (start, f"CUE\n{name}", "#B34700")
        for start, name in zip(data["cue_starts"], data["instructions"], strict=True)
    ]
    for start, text, color in labels:
        axes[0].annotate(
            text,
            (start, 1.05),
            xycoords=("data", "axes fraction"),
            ha="center",
            fontsize=8.5,
            color=color,
        )
    axes[-1].set_xlabel("Time step")
    return fig


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    needed = ("calibration.csv", "calibration.yaml", "results.csv", "tolerance.csv", "stream.npz")
    missing = [name for name in needed if not (DATA / name).exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} in {DATA}. Run evaluate.py first.")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    FIGURES.mkdir(exist_ok=True)
    figures = {
        "calibration": draw_calibration(),
        "ears": draw_ears(config),
        "tolerance": draw_tolerance(config),
        "stream": draw_stream(),
    }
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.png", dpi=180)
        print(f"Saved {FIGURES / name}.png")


if __name__ == "__main__":
    main()
