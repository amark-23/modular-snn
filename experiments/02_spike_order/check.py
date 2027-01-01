"""Check that spike counts alone do not reveal the answer. Saves data/count_only.csv.

A linear classifier is fitted to the number of spikes per channel, with timing removed.
"""

import csv
from pathlib import Path

import torch
import yaml

from tasks import Batch
from tasks.memory import SpikeOrderTask

HERE = Path(__file__).parent
TRAINING_TRIALS = 5_000


def count_features(batch: Batch) -> torch.Tensor:
    counts = batch.inputs.sum(dim=0)
    return torch.cat([counts, torch.ones(len(counts), 1)], dim=1)


def count_only_accuracy(train: Batch, test: Batch) -> float:
    targets = 2.0 * train.labels.unsqueeze(1) - 1.0
    weights = torch.linalg.lstsq(count_features(train), targets).solution
    predictions = (count_features(test) @ weights).squeeze(1) > 0
    return (predictions == test.labels.bool()).float().mean().item()


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    output = HERE / "data" / "count_only.csv"
    output.parent.mkdir(exist_ok=True)
    with open(output, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["gap", "accuracy"])
        for gap in config["gaps"]:
            task = SpikeOrderTask(gap, config["lead_steps"])
            train_rng = torch.Generator().manual_seed(config["seeds"]["training_trials"])
            test_rng = torch.Generator().manual_seed(config["seeds"]["test_trials"])
            accuracy = count_only_accuracy(
                task.sample(TRAINING_TRIALS, train_rng),
                task.sample(config["test_trials"], test_rng),
            )
            writer.writerow([gap, accuracy])
            print(f"gap {gap}: count-only accuracy {accuracy:.3f}")


if __name__ == "__main__":
    main()
