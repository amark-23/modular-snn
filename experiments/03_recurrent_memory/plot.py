"""Draw accuracy, learning, activity (one trial) and average_activity in figures/ from data/."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
DATA = HERE / "data"
FIGURES = HERE / "figures"
GREY = "#6B6B6B"
GROUP_COLORS = ["#0072B2", "#D55E00"]
HOLDING_COLOR = "#117A5B"
OTHER_COLOR = "#9A9A9A"
CONDITIONS = {
    "loop": ("With loop", "#117A5B", "-", "o"),
    "no_loop": ("Without loop", "#8A5A00", "--", "s"),
    "loop_cut": ("Loop cut after training", "#B3307A", "-.", "^"),
}


def legend_right(ax: Axes) -> None:
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)


def draw_accuracy(config: dict) -> Figure:
    with open(DATA / "results.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    gaps = [*config["gaps"], config["unseen_gap"]]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for condition, (label, color, style, marker) in CONDITIONS.items():
        scores = [100 * float(row["accuracy"]) for row in rows if row["condition"] == condition]
        ax.plot(gaps, scores, style, marker=marker, color=color, label=label)
    ax.axhline(50, color=GREY, lw=0.9, ls=":", label="Guessing")
    ax.set_xscale("log")
    ax.set_xticks(gaps, [*map(str, config["gaps"]), f"{config['unseen_gap']}\n(not trained on)"])
    ax.minorticks_off()
    ax.set_ylim(40, 104)
    ax.set(xlabel="Gap between bursts (time steps)", ylabel="Accuracy on new trials (%)")
    ax.set_title("Order judgement with fast-forgetting neurons", loc="left")
    legend_right(ax)
    return fig


def draw_learning(config: dict, window: int = 50) -> Figure:
    gaps = config["gaps"]
    fig, axes = plt.subplots(1, len(gaps), figsize=(8.5, 3), sharey=True, layout="constrained")
    for ax, gap in zip(axes, gaps, strict=True):
        for memory in config["memories"]:
            label, color, style, _ = CONDITIONS[memory]
            losses = np.load(DATA / f"{memory}_gap{gap}" / "losses.npy")
            smooth = np.convolve(losses, np.ones(window) / window, mode="valid")
            ax.plot(np.arange(len(smooth)) + window, smooth, style, color=color, label=label)
        ax.axhline(np.log(2), color=GREY, lw=0.9, ls=":", label="Guessing")
        ax.set_title(f"Gap {gap}", loc="left")
        ax.set_xlabel("Update at this gap")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel(f"Loss (mean of {window} updates)")
    legend_right(axes[-1])
    return fig


def draw_raster(ax: Axes, spikes: np.ndarray, colors: list[str]) -> None:
    for channel, color in enumerate(colors):
        times = np.flatnonzero(spikes[:, channel])
        ax.plot(times, np.full(len(times), channel), "|", color=color, ms=3.5, mew=1.2)
    ax.set_ylim(len(colors), -1)


def burst_start(spikes: np.ndarray, steps: int = 3) -> int:
    """First step of the window in which a channel group spikes the most."""
    return int(np.convolve(spikes.sum(axis=1), np.ones(steps), mode="valid").argmax())


def holds_memory(activity: np.ndarray, waits: list[tuple[int, int]]) -> np.ndarray:
    """Neurons that spike in at least a fifth of the steps late in the wait of either trial."""
    rates = [
        activity[(start + end) // 2 : end, trial].mean(axis=0)
        for trial, (start, end) in enumerate(waits)
    ]
    return np.max(rates, axis=0) >= 0.2


def draw_activity() -> Figure:
    """Input and memory spikes in two trials, with the neurons that hold the memory marked."""
    data = np.load(DATA / "examples.npz")
    inputs = data["inputs"]
    half = inputs.shape[2] // 2
    bursts = [
        (burst_start(inputs[:, trial, :half]), burst_start(inputs[:, trial, half:]))
        for trial in (0, 1)
    ]
    waits = [(min(pair), max(pair)) for pair in bursts]
    fig, axes = plt.subplots(
        3, 2, figsize=(9, 7.5), sharex=True, sharey="row", layout="constrained"
    )
    for trial, title in enumerate(["A comes first", "B comes first"]):
        axes[0, trial].set_title(title, loc="left", pad=20)
        draw_raster(
            axes[0, trial],
            inputs[:, trial],
            [GROUP_COLORS[0]] * half + [GROUP_COLORS[1]] * half,
        )
        for ax, memory in zip(axes[1:, trial], ["loop", "no_loop"], strict=True):
            holding = holds_memory(data[memory], waits)
            order = np.argsort(~holding, kind="stable")
            colors = [HOLDING_COLOR if holding[i] else OTHER_COLOR for i in order]
            draw_raster(ax, data[memory][:, trial][:, order], colors)
            ax.set_yticks([])
        for name, start, color in zip("AB", bursts[trial], GROUP_COLORS, strict=True):
            for ax in axes[:, trial]:
                ax.axvspan(start - 1, start + 3, color=color, alpha=0.18, lw=0)
            axes[0, trial].annotate(
                f"Burst {name}",
                (start + 1, 1.02),
                xycoords=("data", "axes fraction"),
                ha="center",
                color=color,
            )
        axes[2, trial].set_xlabel("Time step")
    axes[0, 0].set_yticks([half / 2, 1.5 * half], ["Group A", "Group B"])
    axes[1, 0].set_ylabel("Memory neurons\n(with loop)")
    axes[2, 0].set_ylabel("Memory neurons\n(without loop)")
    fig.legend(
        handles=[
            Line2D([], [], color=HOLDING_COLOR, lw=4, label="Keeps firing through the wait"),
            Line2D([], [], color=OTHER_COLOR, lw=4, label="Other memory neurons"),
        ],
        loc="outside lower center",
        ncols=2,
        frameon=False,
    )
    return fig


def draw_average_activity(config: dict) -> Figure:
    """Heatmaps of the chance that each memory neuron spikes at each step."""
    data = np.load(DATA / "average_activity.npz")
    first, gap = int(data["first_burst"]), int(data["gap"])
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, layout="constrained")
    for row, memory in enumerate(config["memories"]):
        rates = data[memory]
        late_wait = rates[first + gap // 2 : first + gap].max(axis=1).mean(axis=0)
        response_to_a = rates[first : first + gap // 2, 0].mean(axis=0)
        order = np.lexsort((-response_to_a, -late_wait.round(1)))
        for trial, title in enumerate(["A comes first", "B comes first"]):
            ax = axes[row, trial]
            image = ax.imshow(
                rates[:, trial][:, order].T,
                aspect="auto",
                cmap="viridis",
                vmin=0,
                vmax=1,
                interpolation="nearest",
                extent=(-first, len(rates) - first, len(order), 0),
            )
            for name, start in zip("AB" if trial == 0 else "BA", (0, gap), strict=True):
                ax.axvline(start, color="white", lw=1, ls=":")
                if row == 0:
                    ax.annotate(
                        f"Burst {name}",
                        (start, 1.02),
                        xycoords=("data", "axes fraction"),
                        ha="center",
                    )
            ax.set_yticks([])
            if row == 0:
                ax.set_title(title, loc="left", pad=20)
        axes[row, 0].set_ylabel(f"Memory neurons\n({CONDITIONS[memory][0].lower()})")
    for ax in axes[1]:
        ax.set_xlabel("Steps after the first burst")
    fig.colorbar(image, ax=axes, label="Chance of firing at each step", shrink=0.7)
    return fig


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    missing = [
        name
        for name in ("results.csv", "examples.npz", "average_activity.npz")
        if not (DATA / name).exists()
    ]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} in {DATA}. Run evaluate.py first.")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    FIGURES.mkdir(exist_ok=True)
    figures = {
        "accuracy": draw_accuracy(config),
        "learning": draw_learning(config),
        "activity": draw_activity(),
        "average_activity": draw_average_activity(config),
    }
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.png", dpi=180)
        print(f"Saved {FIGURES / name}.png")


if __name__ == "__main__":
    main()
