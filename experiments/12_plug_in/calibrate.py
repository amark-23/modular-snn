"""Find how many wires of a switch one line of the port must drive. Nothing is trained.

Saves calibration.csv and calibration.yaml in data/.
"""

import csv
from pathlib import Path

import torch
import yaml
from system import build_body, build_ear, random_codes

from library import CHANNELS
from modsnn.core import simulate
from tasks.memory import InstructedItemTask, Instruction
from training import recent_counts

HERE = Path(__file__).parent
DATA = HERE / "data"


@torch.no_grad()
def digit_shares(fan_out: int, config: dict) -> dict[str, float]:
    """Share of single digits that are stored, and compared, correctly."""
    calibration, reading = config["calibration"], config["reading"]
    codes = random_codes(config["seeds"]["ear_a"], config)
    body = build_body(fan_out, config["at_least"], config)
    body.plug(0, build_ear(codes, config))
    task = InstructedItemTask(
        num_items=config["words"],
        blocks=[(Instruction.STORE, calibration["items_per_trial"])],
        gap_range=(calibration["gap"], calibration["gap"]),
        answer_steps=reading["answer_steps"],
        channels_per_group=CHANNELS,
    )
    generator = torch.Generator().manual_seed(config["seeds"]["calibration"])
    streams = task.draw(calibration["trials"], generator)
    states = simulate(body, task.build_inputs(streams, generator)).states
    different = torch.stack([state.central.different for state in states])
    held = torch.stack([state.central.units.held for state in states])

    sent = codes[streams.patterns.squeeze(2)].bool()  # (trials, items, digits)
    trials = torch.arange(len(sent)).unsqueeze(1)
    starts = streams.pattern_starts
    counts = recent_counts(different, reading["answer_steps"])
    found = counts[starts + reading["answer_steps"], trials] > reading["spike_threshold"]
    changed = sent[:, 1:] != sent[:, :-1]

    on_off = held.reshape(len(held), len(sent), -1, 2)[starts + calibration["gap"] - 1, trials]
    stored = (on_off[..., 0] == sent) & (on_off[..., 1] == ~sent)
    return {
        "stored": stored.float().mean().item(),
        "same_quiet": (~found[:, 1:][~changed]).float().mean().item(),
        "different_found": found[:, 1:][changed].float().mean().item(),
    }


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    print("Single digits handled correctly")
    rows = []
    for fan_out in config["calibration"]["fan_out"]:
        shares = digit_shares(fan_out, config)
        rows.append({"fan_out": fan_out} | shares | {"lowest": min(shares.values())})
        text = "  ".join(f"{name} {100 * share:6.2f}%" for name, share in shares.items())
        print(f"  {fan_out} wires:  {text}", flush=True)

    best = max(rows, key=lambda row: row["lowest"])
    DATA.mkdir(exist_ok=True)
    with open(DATA / "calibration.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (DATA / "calibration.yaml").write_text(yaml.safe_dump({"fan_out": best["fan_out"]}))
    print(f"\nChosen: {best['fan_out']} wires")
    if best["lowest"] < config["calibration"]["lowest_share"]:
        print("WARNING: single digits are not reliable enough even with the best number.")
        print("Copy this output into the chat before you run evaluate.py.")
    else:
        print("Digits are reliable. Run evaluate.py next.")


if __name__ == "__main__":
    main()
