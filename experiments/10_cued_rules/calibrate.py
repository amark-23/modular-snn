"""Find how strongly a change of rule must drive the turn-taker. Nothing is trained.

Tries every number of wires in config.yaml and measures how often the turn moves when
it should and stays when it should. Saves calibration.csv and calibration.yaml in data/.
"""

import csv
from pathlib import Path

import torch
import yaml
from blocks import build_selector
from torch import Tensor
from trained_blocks import CHANNELS, read_settings

from modsnn.core import simulate
from modsnn.networks import CuedSelector
from tasks import TWO_BACK, CuedTurnTask
from tasks.rules import follow_turns
from training import recent_counts

HERE = Path(__file__).parent
DATA = HERE / "data"
READING_WINDOW = 3  # steps over which the turn is read


def build_task(config: dict) -> CuedTurnTask:
    calibration = config["calibration"]
    return CuedTurnTask(
        num_events=calibration["events_per_trial"],
        gap_range=tuple(calibration["gap_range"]),
        kept_steps=5,
        settle_steps=calibration["gap_range"][0],
        channels_per_group=CHANNELS,
    )


@torch.no_grad()
def event_shares(
    selector: CuedSelector, inputs: Tensor, is_cue: Tensor, rules: Tensor, starts: Tensor
) -> dict[str, float]:
    """For each kind of event, the share after which the turn moved, or stayed, as it should."""
    counts = recent_counts(simulate(selector, inputs).spikes, READING_WINDOW)
    shown = counts[:, :, 1] > counts[:, :, 0]  # (time, batch): whether copy 2 has the turn
    trials = torch.arange(len(starts)).unsqueeze(1)
    before = shown[starts - 1, trials]
    after = torch.cat([before[:, 1:], shown[-1].unsqueeze(1)], dim=1)

    turns = follow_turns(is_cue, rules)
    should_move = turns[:, 1:] != turns[:, :-1]
    correct = ((before != after) == should_move).float()
    later = torch.arange(starts.shape[1]) > 0  # the first cue has nothing to differ from
    kinds = {
        "changed_cue": is_cue & should_move,
        "repeated_cue": is_cue & ~should_move & later,
        "first_cue": is_cue & ~later,
        "two_back": ~is_cue & (rules == TWO_BACK),
        "one_back": ~is_cue & (rules != TWO_BACK),
    }
    return {name: correct[selected].mean().item() for name, selected in kinds.items()}


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    calibration = config["calibration"]
    read_settings((HERE / config["turn_taker_folder"]).resolve(), "09")
    task = build_task(config)
    generator = torch.Generator().manual_seed(config["seeds"]["calibration"])
    events = task.draw(calibration["trials"], generator)
    inputs = task.build(*events, task.num_steps, generator).inputs

    print("Events after which the turn is right")
    rows = []
    for wires in calibration["change_wires"]:
        shares = event_shares(build_selector(wires, config), inputs, *events)
        rows.append({"change_wires": wires} | shares | {"lowest": min(shares.values())})
        text = "  ".join(f"{name} {100 * share:5.1f}%" for name, share in shares.items())
        print(f"  {wires} wires:  {text}", flush=True)

    best = max(rows, key=lambda row: row["lowest"])
    DATA.mkdir(exist_ok=True)
    with open(DATA / "calibration.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (DATA / "calibration.yaml").write_text(yaml.safe_dump({"change_wires": best["change_wires"]}))
    print(f"\nChosen: {best['change_wires']} wires")
    if best["lowest"] < calibration["lowest_share"]:
        print("WARNING: one kind of event is handled badly even with the best number of wires.")
        print("Copy this output into the chat before you run evaluate.py.")
    else:
        print("Every kind of event is handled well. Run evaluate.py next.")


if __name__ == "__main__":
    main()
