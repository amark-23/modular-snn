"""Draw the distances, the codes and the words in figures/ from data/."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

HERE = Path(__file__).parent
DATA = HERE / "data"
FIGURES = HERE / "figures"
BLUE, PINK, GREY = "#0072B2", "#B3307A", "#6B6B6B"
TITLES = {
    "fixed_rule": "Fixed rule, nothing learned",
    "three_groups": "Three pitch groups",
    "one_group": "One group",
    "no_voice_changes": "Three pitch groups, no voice changes",
}


def draw_distances(config: dict) -> Figure:
    """One panel per version, for pairs of the two voices never heard."""
    data = np.load(DATA / "distances.npz")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True, layout="constrained")
    for ax, (name, title) in zip(axes.flat, TITLES.items(), strict=True):
        same = 100 * data[f"{name}/same_word_other_voice"]
        other = 100 * data[f"{name}/other_word_other_voice"]
        digits = np.arange(len(same))
        ax.fill_between(digits, same, step="mid", color=BLUE, alpha=0.25)
        ax.step(digits, same, where="mid", color=BLUE, lw=1.8, label="Same word")
        ax.step(digits, other, where="mid", color=PINK, lw=1.8, ls="--", label="Other word")
        limit = config["port_limit"] - 0.5
        ax.axvline(limit, color=GREY, lw=1.2, ls=":", label="Limit of the port")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlim(0, digits[-1])
        ax.set_ylim(bottom=0)
    fig.supxlabel(f"Digits that differ, of {digits[-1]}", fontsize=10)
    fig.supylabel("Pairs of recordings (%)", fontsize=10)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    return fig


def draw_codes() -> Figure:
    """One row per recording. Recordings of the same word are next to each other."""
    data = np.load(DATA / "codes.npz")
    codes, words, names = data["codes"], data["code_words"], data["names"]
    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    colors = ListedColormap(["#F1EFE8", "#3C3489"])
    ax.imshow(codes, aspect="auto", cmap=colors, vmin=0, vmax=1, interpolation="nearest")
    starts = np.flatnonzero(np.diff(words, prepend=-1))
    for start in starts[1:]:
        ax.axhline(start - 0.5, color="white", lw=2.5)
    ends = np.append(starts[1:], len(words))
    ax.set_yticks((starts + ends - 1) / 2, [names[words[start]] for start in starts])
    ax.tick_params(axis="y", length=0)
    ax.set(xlabel="Digit of the code (dark: on)", ylabel="Recordings, by word")
    ax.set_title("Codes for two voices that the ear never heard", loc="left")
    return fig


def draw_words(config: dict) -> Figure:
    """Mean distance between every two words."""
    data = np.load(DATA / "codes.npz")
    values, names = data["distances"], data["names"]
    fig, ax = plt.subplots(figsize=(9, 7.6), layout="constrained")
    image = ax.imshow(values, cmap="viridis", vmin=0)
    middle = np.nanmax(values) / 2
    for (row, column), value in np.ndenumerate(values):
        if np.isfinite(value):
            color = "white" if value < middle else "black"
            ax.text(column, row, f"{value:.0f}", ha="center", va="center", fontsize=7, color=color)
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_title("Digits that differ between two words, for two voices", loc="left")
    fig.colorbar(image, ax=ax, label=f"Mean (the port needs {config['port_limit']})", shrink=0.8)
    return fig


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    missing = [name for name in ("distances.npz", "codes.npz") if not (DATA / name).exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} in {DATA}. Run evaluate.py first.")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    FIGURES.mkdir(exist_ok=True)
    figures = {
        "distances": draw_distances(config),
        "codes": draw_codes(),
        "words": draw_words(config),
    }
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.png", dpi=180)
        print(f"Saved {FIGURES / name}.png")


if __name__ == "__main__":
    main()
