"""Measure how far apart the simple codes of two recordings are.

Saves distances.npz, scores.csv and sounds.npz in data/.
"""

import csv
from pathlib import Path

import numpy as np
import yaml
from pairs import KINDS, draw_pairs

from datasets import SpokenDigits, load_spoken_digits
from library import SimpleCode

HERE = Path(__file__).parent
DATA = HERE / "data"


def distances(codes: np.ndarray, sounds: SpokenDigits, config: dict) -> dict[str, np.ndarray]:
    """Number of differing digits for random pairs of every kind."""
    generator = np.random.default_rng(config["seeds"]["pairs"])
    result = {}
    for name, (same_word, same_voice) in KINDS.items():
        pairs = draw_pairs(
            sounds.labels, sounds.speakers, same_word, same_voice, config["pairs"], generator
        )
        result[name] = (codes[pairs[:, 0]] != codes[pairs[:, 1]]).sum(axis=1)
    return result


def accuracy(result: dict[str, np.ndarray], limit: int) -> tuple[float, float]:
    """Share of same and of different words that are judged correctly, for two voices."""
    same = (result["same_word_other_voice"] < limit).mean()
    different = (result["other_word_other_voice"] >= limit).mean()
    return float(same), float(different)


def best_limit(result: dict[str, np.ndarray], digits: int) -> int:
    return max(range(digits + 2), key=lambda limit: sum(accuracy(result, limit)))


def pick_sounds(sounds: SpokenDigits, config: dict) -> dict[str, np.ndarray]:
    """A few words, each by the same few speakers."""
    generator = np.random.default_rng(config["seeds"]["shown"])
    speakers = np.unique(sounds.speakers)[: config["shown_speakers"]]
    words = generator.permutation(len(sounds.words))[: config["shown_words"]]
    chosen = []
    for word in words:
        for speaker in speakers:
            fitting = np.flatnonzero((sounds.labels == word) & (sounds.speakers == speaker))
            if len(fitting) == 0:
                raise SystemExit("A shown speaker never says a shown word. Change seeds.shown.")
            chosen.append(fitting[0])
    return {
        "spikes": sounds.spikes[chosen],
        "words": np.array([sounds.words[word] for word in words]),
        "speakers": speakers,
    }


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    train, test = load_spoken_digits("train"), load_spoken_digits("test")
    code = SimpleCode(train.spikes, config["time_slices"], config["frequency_ranges"])
    digits = config["time_slices"] * config["frequency_ranges"]

    found = distances(code(test.spikes), test, config)
    limit = best_limit(distances(code(train.spikes), train, config), digits)

    print(f"Digits that differ between two recordings, of {digits}")
    for name, values in found.items():
        low, middle, high = np.percentile(values, [5, 50, 95])
        print(f"  {name:24} median {middle:4.0f}, 90% of pairs between {low:.0f} and {high:.0f}")

    print("\nSame word or not, for two different voices")
    rows = []
    for name, used in (("port", config["port_limit"]), ("best", limit)):
        same, different = accuracy(found, used)
        rows.append({"limit": name, "digits": used, "same": same, "different": different})
        print(
            f"  different from {used:2} digits on:  same word {100 * same:5.1f}%  "
            f"other word {100 * different:5.1f}%  mean {50 * (same + different):5.1f}%"
        )

    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "distances.npz", digits=digits, **found)
    np.savez(DATA / "sounds.npz", **pick_sounds(train, config))
    with open(DATA / "scores.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved the results in {DATA}")


if __name__ == "__main__":
    main()
