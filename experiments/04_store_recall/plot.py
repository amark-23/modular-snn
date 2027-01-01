"""Draw accuracy, recall, memory and learning in figures/ from data/."""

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
GREY = "#6B6B6B"
LINES = [
    ("intact", "trained", "Patterns seen in training", "#117A5B", "-", "o"),
    ("intact", "held_out", "New patterns", "#0072B2", "--", "s"),
    ("loop_cut", "trained", "Loop cut", "#B3307A", "-.", "^"),
    ("no_signal", "trained", "No recall signal", "#8A5A00", ":", "D"),
]


def pattern_names(patterns: np.ndarray, held_out: np.ndarray) -> list[str]:
    names = ["".join(str(int(on)) for on in pattern) for pattern in patterns]
    return [f"{name} (new)" if new else name for name, new in zip(names, held_out, strict=True)]


def draw_accuracy(config: dict) -> Figure:
    with open(DATA / "results.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    waits = config["test_waits"]
    longest_trained = max(config["longest_waits"])
    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    for condition, patterns, label, color, style, marker in LINES:
        scores = [
            100 * float(row["pattern_accuracy"])
            for row in rows
            if row["condition"] == condition and row["patterns"] == patterns
        ]
        ax.plot(waits, scores, style, marker=marker, color=color, label=label)
    guessing = 100 / 2 ** config["groups"]
    ax.axhline(guessing, color=GREY, lw=0.9, ls=(0, (1, 3)), label="Guessing")
    names = [f"{w}\n(not trained on)" if w > longest_trained else str(w) for w in waits]
    ax.set_xscale("log")
    ax.set_xticks(waits, names)
    ax.minorticks_off()
    ax.set_ylim(-4, 104)
    ax.set(xlabel="Wait (time steps)", ylabel="Whole pattern recalled (%)")
    ax.set_title("Recall by length of the wait", loc="left")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)
    return fig


def draw_grid(ax: Axes, values: np.ndarray, names: list[str], title: str):
    image = ax.imshow(values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(values.shape[1]), [str(i + 1) for i in range(values.shape[1])])
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Group")
    ax.set_title(title, loc="left")
    return image


def draw_recall() -> Figure:
    """The patterns that were shown beside the patterns that came back."""
    data = np.load(DATA / "activity.npz")
    names = pattern_names(data["patterns"], data["held_out"])
    fig, axes = plt.subplots(1, 2, figsize=(7, 5.5), sharey=True, layout="constrained")
    draw_grid(axes[0], data["patterns"], names, "Shown")
    image = draw_grid(axes[1], data["answers"], names, f"Recalled after {int(data['wait'])} steps")
    axes[0].set_ylabel("Pattern")
    fig.colorbar(image, ax=axes, label="Share of trials in which the group is on", shrink=0.7)
    return fig


def draw_memory() -> Figure:
    """Activity of each store neuron late in the wait, for each pattern."""
    data = np.load(DATA / "activity.npz")
    patterns, rates = data["patterns"], data["memory"]
    names = pattern_names(patterns, data["held_out"])
    effect = np.stack(
        [
            rates[patterns[:, group] == 1].mean(axis=0)
            - rates[patterns[:, group] == 0].mean(axis=0)
            for group in range(patterns.shape[1])
        ]
    )
    strongest = np.abs(effect).argmax(axis=0)
    active = rates.max(axis=0) >= 0.05
    order = [i for i in np.lexsort((-np.abs(effect).max(axis=0), strongest)) if active[i]]
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    if not order:
        ax.text(0.5, 0.5, "No neuron is active during the wait", ha="center", va="center")
        ax.set_axis_off()
        return fig
    image = ax.imshow(rates[:, order], cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(names)), names)
    ax.set_xticks([])
    counts = [sum(strongest[i] == group for i in order) for group in range(patterns.shape[1])]
    edge = 0
    for group, count in enumerate(counts):
        if count:
            ax.text(edge + (count - 1) / 2, -0.9, f"Group {group + 1}", ha="center", fontsize=9)
            edge += count
            ax.axvline(edge - 0.5, color="white", lw=1.2)
    ax.set(xlabel="Store neurons, by the group that affects them most", ylabel="Pattern shown")
    ax.set_title("What the store keeps late in the wait", loc="left", pad=20)
    fig.colorbar(image, ax=ax, label="Spikes per step", shrink=0.8)
    return fig


def draw_learning(window: int = 50) -> Figure:
    losses = np.load(DATA / "losses.npz")
    fig, ax = plt.subplots(figsize=(7.5, 3.5), layout="constrained")
    start = 0
    for index, stage in enumerate(losses.files):
        values = losses[stage]
        smooth = np.convolve(values, np.ones(window) / window, mode="valid")
        ax.plot(start + window + np.arange(len(smooth)), smooth, color="#117A5B")
        if index:
            ax.axvline(start, color=GREY, lw=0.8, ls=":")
        ax.text(
            start + len(values) / 2,
            1.02,
            f"Up to {stage.removeprefix('wait_')}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            fontsize=9,
        )
        start += len(values)
    ax.set_ylim(bottom=0)
    ax.set(xlabel="Training update", ylabel=f"Loss (mean of {window} updates)")
    ax.set_title("Loss while the longest wait grows", loc="left", pad=20)
    return fig


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    needed = ("results.csv", "activity.npz", "losses.npz")
    missing = [name for name in needed if not (DATA / name).exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} in {DATA}. Run train.py, then evaluate.py.")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    FIGURES.mkdir(exist_ok=True)
    figures = {
        "accuracy": draw_accuracy(config),
        "recall": draw_recall(),
        "memory": draw_memory(),
        "learning": draw_learning(),
    }
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.png", dpi=180)
        print(f"Saved {FIGURES / name}.png")


if __name__ == "__main__":
    main()
