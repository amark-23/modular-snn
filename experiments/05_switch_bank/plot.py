"""Draw comparison, scaling, switch and learning in figures/ from data/."""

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
ONE_BLOCK_RESULTS = HERE.parent / "04_store_recall" / "data" / "results.csv"
GREEN, BLUE, PINK, BROWN, GREY = "#117A5B", "#0072B2", "#B3307A", "#8A5A00", "#6B6B6B"


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def draw_scores(ax: Axes, rows: list[dict[str, str]], x: str, label: str, **style) -> None:
    ax.plot(
        [int(row[x]) for row in rows],
        [100 * float(row["pattern_accuracy"]) for row in rows],
        label=label,
        **style,
    )


def legend_right(ax: Axes) -> None:
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)


def draw_comparison(config: dict) -> Figure:
    """Separate switches against the single block of experiment 04, on the same task."""
    rows, size = read_csv(DATA / "results.csv"), config["compared_size"]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for condition, label, color, style, marker in (
        ("intact", f"{size} switches, any pattern", GREEN, "-", "o"),
        ("loop_cut", f"{size} switches, loops cut", PINK, "-.", "^"),
    ):
        own = [r for r in rows if r["condition"] == condition and int(r["copies"]) == size]
        draw_scores(ax, own, "wait", label, color=color, ls=style, marker=marker)
    if ONE_BLOCK_RESULTS.exists():
        block = [row for row in read_csv(ONE_BLOCK_RESULTS) if row["condition"] == "intact"]
        for patterns, label, color, style, marker in (
            ("trained", "One block, trained patterns", BROWN, ":", "D"),
            ("held_out", "One block, new patterns", BLUE, "--", "s"),
        ):
            own = [row for row in block if row["patterns"] == patterns]
            draw_scores(ax, own, "wait", label, color=color, ls=style, marker=marker)
    else:
        print(f"No results of experiment 04 at {ONE_BLOCK_RESULTS}, so it is not drawn.")
    ax.axhline(100 / 2**size, color=GREY, lw=0.9, ls=(0, (1, 3)), label="Guessing")
    waits, longest_trained = config["test_waits"], max(config["longest_waits"])
    names = [f"{w}\n(not trained on)" if w > longest_trained else str(w) for w in waits]
    ax.set_xscale("log")
    ax.set_xticks(waits, names)
    ax.minorticks_off()
    ax.set_ylim(-4, 104)
    ax.set(xlabel="Wait (time steps)", ylabel="Whole pattern recalled (%)")
    ax.set_title(f"Recall of {size} groups", loc="left")
    legend_right(ax)
    return fig


def draw_scaling(config: dict) -> Figure:
    """Whole patterns recalled by banks of different sizes."""
    wait, sizes = max(config["longest_waits"]), config["bank_sizes"]
    rows = [
        row
        for row in read_csv(DATA / "results.csv")
        if row["condition"] == "intact" and int(row["wait"]) == wait
    ]
    one_switch = next(float(row["output_accuracy"]) for row in rows if int(row["copies"]) == 1)
    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    draw_scores(ax, rows, "copies", "Measured", color=GREEN, marker="o")
    steps = np.arange(1, max(sizes) + 1)
    ax.plot(
        steps, 100 * one_switch**steps, color=GREY, ls="--", label="If mistakes are independent"
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [str(size) for size in sizes])
    ax.minorticks_off()
    ax.set_ylim(0, 104)
    ax.set(xlabel="Switches in the bank", ylabel="Whole pattern recalled (%)")
    ax.set_title(f"Copies of one trained switch, wait {wait}", loc="left")
    legend_right(ax)
    return fig


def draw_switch() -> Figure:
    """Heatmaps of the store neurons of one switch, when it is shown off and on."""
    data = np.load(DATA / "activity.npz")
    rates, shown, recall = data["rates"], int(data["input_step"]), int(data["recall_step"])
    wait = rates[(shown + recall) // 2 : recall].mean(axis=0)
    order = np.argsort(wait[0] - wait[1])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, layout="constrained")
    for label, (ax, title) in enumerate(zip(axes, ("Shown: off", "Shown: on"), strict=True)):
        image = ax.imshow(
            rates[:, label][:, order].T,
            aspect="auto",
            cmap="viridis",
            vmin=0,
            vmax=1,
            interpolation="nearest",
            extent=(-shown, len(rates) - shown, len(order), 0),
        )
        for step, name in ((0, "Input"), (recall - shown, "Recall")):
            ax.axvline(step, color="white", lw=1, ls=":")
            ax.annotate(name, (step, 1.02), xycoords=("data", "axes fraction"), ha="center")
        ax.set_title(title, loc="left", pad=20)
        ax.set_xlabel("Steps after the input")
        ax.set_yticks([])
    axes[0].set_ylabel("Store neurons of one switch")
    fig.colorbar(image, ax=axes, label="Chance of firing", shrink=0.8)
    return fig


def draw_learning(window: int = 50) -> Figure:
    losses = np.load(DATA / "losses.npz")
    fig, ax = plt.subplots(figsize=(7.5, 3.5), layout="constrained")
    start = 0
    for index, stage in enumerate(losses.files):
        values = losses[stage]
        smooth = np.convolve(values, np.ones(window) / window, mode="valid")
        ax.plot(start + window + np.arange(len(smooth)), smooth, color=GREEN)
        if index:
            ax.axvline(start, color=GREY, lw=0.8, ls=":")
        ax.text(
            start + len(values) / 2,
            1.02,
            stage.removeprefix("wait_"),
            transform=ax.get_xaxis_transform(),
            ha="center",
            fontsize=9,
        )
        start += len(values)
    ax.set_ylim(bottom=0)
    ax.set(xlabel="Training update", ylabel=f"Loss (mean of {window} updates)")
    ax.set_title("Loss of one switch, by longest wait", loc="left", pad=20)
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
        "comparison": draw_comparison(config),
        "scaling": draw_scaling(config),
        "switch": draw_switch(),
        "learning": draw_learning(),
    }
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.png", dpi=180)
        print(f"Saved {FIGURES / name}.png")


if __name__ == "__main__":
    main()
