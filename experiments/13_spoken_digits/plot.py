"""Draw sounds and distances in figures/ from data/."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.figure import Figure

HERE = Path(__file__).parent
DATA = HERE / "data"
FIGURES = HERE / "figures"
GREEN, BLUE, PINK, BROWN, GREY = "#117A5B", "#0072B2", "#B3307A", "#8A5A00", "#6B6B6B"
STEP_SECONDS = 0.01


def draw_sounds() -> Figure:
    """Words in rows, speakers in columns."""
    data = np.load(DATA / "sounds.npz")
    words, speakers = data["words"], data["speakers"]
    spikes = data["spikes"].reshape(len(words), len(speakers), *data["spikes"].shape[1:])
    last = np.flatnonzero(spikes.sum(axis=(0, 1, 3)))[-1] + 1
    fig, axes = plt.subplots(
        len(words),
        len(speakers),
        figsize=(10, 6.4),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for row, word in enumerate(words):
        for column, speaker in enumerate(speakers):
            ax = axes[row, column]
            image = ax.imshow(
                spikes[row, column, :last].T,
                aspect="auto",
                origin="lower",
                cmap="viridis",
                vmin=0,
                vmax=np.percentile(spikes[spikes > 0], 98),
                interpolation="nearest",
                extent=(0, last * STEP_SECONDS, 0, spikes.shape[3]),
            )
            if row == 0:
                ax.set_title(f"Speaker {speaker}", fontsize=10)
        axes[row, 0].set_ylabel(f"“{word}”\nBand")
    fig.supxlabel("Seconds", fontsize=10)
    fig.colorbar(image, ax=axes, label="Spikes per band and step", shrink=0.7)
    return fig


def draw_distances(config: dict) -> Figure:
    """Shares of pairs by the number of digits in which their codes differ."""
    data = np.load(DATA / "distances.npz")
    lines = [
        ("same_word_same_voice", "Same word, same voice", GREEN, "-"),
        ("same_word_other_voice", "Same word, other voice", BLUE, "--"),
        ("other_word_same_voice", "Other word, same voice", BROWN, ":"),
        ("other_word_other_voice", "Other word, other voice", PINK, "-."),
    ]
    digits = np.arange(int(data["digits"]) + 1)
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for name, label, color, style in lines:
        shares = np.bincount(data[name], minlength=len(digits)) / len(data[name])
        ax.plot(digits, 100 * shares, style, color=color, lw=2, label=label)
    ax.axvline(config["port_limit"], color=GREY, lw=1, ls=(0, (1, 3)), label="Limit of the port")
    ax.set_xlim(
        0, np.flatnonzero(sum(np.bincount(data[n], minlength=len(digits)) for n, *_ in lines))[-1]
    )
    ax.set_ylim(bottom=0)
    ax.set(xlabel=f"Digits that differ, of {digits[-1]}", ylabel="Pairs of recordings (%)")
    ax.set_title("Two recordings, coded by a fixed rule", loc="left")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)
    return fig


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    missing = [name for name in ("sounds.npz", "distances.npz") if not (DATA / name).exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} in {DATA}. Run evaluate.py first.")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    FIGURES.mkdir(exist_ok=True)
    for name, fig in {"sounds": draw_sounds(), "distances": draw_distances(config)}.items():
        fig.savefig(FIGURES / f"{name}.png", dpi=180)
        print(f"Saved {FIGURES / name}.png")


if __name__ == "__main__":
    main()
