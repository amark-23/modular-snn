"""Compare the ears with each other and with the fixed rule of experiment 13.

Saves scores.csv, distances.npz and codes.npz in data/.
"""

import csv
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import yaml
from sounds import Sounds, load_sounds, split_training
from torch import Tensor

from library import SimpleCode, build_ear
from training import best_limit, code_distances, judge_pairs, pair_mask

HERE = Path(__file__).parent
DATA = HERE / "data"
FIXED_RULE = "fixed_rule"
IDLE = 0.03  # a digit is idle if it has the same value in all but this share of recordings
KINDS = {
    "same_word_same_voice": (True, True),
    "same_word_other_voice": (True, False),
    "other_word_same_voice": (False, True),
    "other_word_other_voice": (False, False),
}
Coder = Callable[[Sounds], Tensor]  # gives the codes of recordings, True for on


def ear_coder(name: str, config: dict) -> Coder:
    path = DATA / f"{name}.pt"
    if not path.exists():
        raise SystemExit(f"{name} is not trained yet. Run train.py first.")
    ear = build_ear(config["ear"], config["versions"][name]["groups"])
    ear.load_state_dict(torch.load(path, weights_only=True))
    return lambda sounds: ear.hear(sounds.spikes.transpose(0, 1)).codes


def fixed_coder(training: Sounds, config: dict) -> Coder:
    rule = SimpleCode(training.spikes.numpy(), **config["fixed_rule"])
    return lambda sounds: torch.from_numpy(rule(sounds.spikes.numpy()))


def histograms(distances: Tensor, sounds: Sounds, digits: int) -> dict[str, np.ndarray]:
    """Share of pairs by number of differing digits, for every kind of pair."""
    result = {}
    for kind, (same_word, same_voice) in KINDS.items():
        values = distances[pair_mask(sounds.words, sounds.voices, same_word, same_voice)]
        result[kind] = (torch.bincount(values, minlength=digits + 1) / len(values)).numpy()
    return result


def word_distances(distances: Tensor, sounds: Sounds) -> np.ndarray:
    """Mean differing digits between every two words, for pairs of two voices."""
    count = len(sounds.names)
    result = np.full((count, count), np.nan)
    two_voices = sounds.voices[:, None] != sounds.voices[None, :]
    for first in range(count):
        for second in range(count):
            pairs = (sounds.words[:, None] == first) & (sounds.words[None, :] == second)
            values = distances[pairs & two_voices]
            if len(values):
                result[first, second] = values.float().mean().item()
    return result


def pick_codes(codes: Tensor, sounds: Sounds, per_voice: int) -> dict[str, np.ndarray]:
    """The first few recordings of every word and voice, in this order."""
    rows = [
        index
        for word in range(len(sounds.names))
        for voice in sounds.voice_numbers()
        for index in torch.nonzero((sounds.words == word) & (sounds.voices == voice))[:per_voice, 0]
    ]
    rows = torch.stack(rows)
    return {"codes": codes[rows].numpy(), "code_words": sounds.words[rows].numpy()}


def score_row(name: str, heard_by: str, codes: Tensor, sounds: Sounds, config: dict) -> dict:
    """Scores at the limit of the port, and at the limit that suits these recordings best."""
    distances = code_distances(codes)
    row = {"version": name, "voices": heard_by}
    limits = {
        "port": config["port_limit"],
        "ideal": best_limit(distances, sounds.words, sounds.voices, codes.shape[1]),
    }
    for limit_name, limit in limits.items():
        same, other = judge_pairs(distances, sounds.words, sounds.voices, limit)
        row |= {
            f"{limit_name}_limit": limit,
            f"{limit_name}_same": same,
            f"{limit_name}_other": other,
            f"{limit_name}_mean": (same + other) / 2,
        }
    on = codes.float().mean(dim=0)
    return row | {"idle_digits": int(((on < IDLE) | (on > 1 - IDLE)).sum())}


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    training, _ = split_training(config["steps"], config["validation_voices"])
    test = load_sounds("test", config["steps"])
    known = training.voice_numbers()
    never_heard = set(test.voice_numbers()) - set(known) - set(config["validation_voices"])
    groups = {"never heard": test.only(sorted(never_heard)), "known": test.only(known)}

    coders = {FIXED_RULE: fixed_coder(training, config)}
    coders |= {name: ear_coder(name, config) for name in config["versions"]}
    rows, saved, shown = [], {}, {}
    for name, coder in coders.items():
        for group, sounds in groups.items():
            codes = coder(sounds)
            rows.append(score_row(name, group, codes, sounds, config))
            if group != "never heard":
                continue
            distances = code_distances(codes)
            for kind, shares in histograms(distances, sounds, codes.shape[1]).items():
                saved[f"{name}/{kind}"] = shares
            if name == config["shown_version"]:
                shown = pick_codes(codes, sounds, config["shown_recordings"])
                shown["distances"] = word_distances(distances, sounds)
                shown["names"] = np.array(sounds.names)
        print(f"Judged {name}", flush=True)

    print(f"\nPairs of two voices judged correctly. Never heard: voices {sorted(never_heard)}")
    print(f"{'':31}different from {config['port_limit']} digits on        ideal limit")
    for row in rows:
        print(
            f"{row['version']:17} {row['voices']:12}"
            f" same {100 * row['port_same']:5.1f}%  other {100 * row['port_other']:5.1f}%"
            f"  mean {100 * row['port_mean']:5.1f}%"
            f"   mean {100 * row['ideal_mean']:5.1f}% at {row['ideal_limit']}"
            f"   idle digits {row['idle_digits']}"
        )
    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "distances.npz", **saved)
    np.savez(DATA / "codes.npz", **shown)
    with open(DATA / "scores.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved the results in {DATA}")


if __name__ == "__main__":
    main()
