"""Train the comparator, and an ordinary network for comparison. Saves both in data/.

python train.py --quick                 short check of the comparator; saves nothing
python train.py                         both networks
python train.py --network modular       only the comparator
python train.py --network ordinary      only the ordinary network
Add --seed 1 to use other starting weights.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from blocks import build_ordinary, build_unit
from task import RoutedTask, build_task

from modsnn.core import Component
from tasks import Batch, Task
from training import PatternLoss, Trainer, TrainingConfig, pattern_scorer, train_to_target

HERE = Path(__file__).parent
DATA = HERE / "data"
PROGRESS_TRIALS = 2000
QUICK_UPDATES = 400
QUICK_ACCURACY = 0.7


def build_trainer(model: Component, task: Task, updates: int, config: dict) -> Trainer:
    return Trainer(
        model=model,
        task=task,
        loss=PatternLoss(config["spike_threshold"]),
        config=TrainingConfig(updates=updates, **config["training"]),
        generator=torch.Generator().manual_seed(config["seeds"]["training_trials"]),
    )


def progress_trials(task: Task, config: dict) -> Batch:
    generator = torch.Generator().manual_seed(config["seeds"]["progress_trials"])
    return task.sample(PROGRESS_TRIALS, generator)


def save(name: str, weights: dict, losses: dict[str, list[float]], config: dict) -> None:
    folder = DATA / name
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(weights, folder / "weights.pt")
    np.savez(folder / "losses.npz", **losses)
    (folder / "settings.yaml").write_text(yaml.safe_dump(config))
    print(f"Saved {folder}")


def warn_below_target(name: str, accuracy: float, target: float, seed: int) -> None:
    if accuracy < target:
        print(f"WARNING: best accuracy {100 * accuracy:.1f}%, target {100 * target:.1f}%.")
        print(
            f"To try other starting weights: python {__file__} --network {name} --seed {seed + 1}"
        )


def train_modular(config: dict, quick: bool) -> None:
    seed, settings = config["seeds"]["weights"], config["comparator_training"]
    torch.manual_seed(seed)
    updates = QUICK_UPDATES if quick else settings["updates"]
    task = RoutedTask(build_task(1, (settings["shortest_wait"], settings["longest_wait"]), config))
    trainer = build_trainer(build_unit(config), task, updates, config)
    print(f"\nComparator for one group, with the frozen switch, seed {seed}")
    losses, accuracy = train_to_target(
        trainer,
        progress_trials(task, config),
        pattern_scorer(config["spike_threshold"]),
        settings["target_accuracy"],
        updates,
    )
    if quick:
        if accuracy >= QUICK_ACCURACY:
            print("\nLearning has started. Run the full training: remove --quick.")
        else:
            print("\nLearning has not started (guessing is 50%). Do not run the full training yet.")
            print("Copy this output into the chat.")
        return
    save("modular", trainer.model.comparator.state_dict(), {"comparator": losses}, config)
    warn_below_target("modular", accuracy, settings["target_accuracy"], seed)


def train_ordinary(config: dict) -> None:
    seed, settings = config["seeds"]["weights"], config["ordinary_training"]
    groups, losses, trainer = config["ordinary"]["groups"], {}, None
    torch.manual_seed(seed)
    for longest in settings["longest_waits"]:
        waits = (settings["shortest_wait"], longest)
        task = build_task(groups, waits, config, first="trained", second="trained")
        if trainer is None:
            trainer = build_trainer(build_ordinary(config), task, settings["updates"], config)
        trainer.task = task
        print(f"\nOrdinary network, {groups} groups, waits up to {longest}, seed {seed}")
        losses[f"wait_{longest}"], accuracy = train_to_target(
            trainer,
            progress_trials(task, config),
            pattern_scorer(config["spike_threshold"]),
            settings["target_accuracy"],
            settings["updates"],
        )
        if accuracy < settings["lowest_accuracy"]:
            print("The network has not learned this wait, so longer waits are skipped.")
            break
    save("ordinary", trainer.model.state_dict(), losses, config)
    warn_below_target("ordinary", accuracy, settings["target_accuracy"], seed)


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    parser = argparse.ArgumentParser(description="Train the networks of experiment 06.")
    parser.add_argument("--quick", action="store_true", help="short check, saves nothing")
    parser.add_argument("--network", choices=["modular", "ordinary"])
    parser.add_argument("--seed", type=int, help="replaces seeds.weights from config.yaml")
    args = parser.parse_args()
    if args.seed is not None:
        config["seeds"]["weights"] = args.seed

    try:
        if args.quick or args.network != "ordinary":
            train_modular(config, quick=args.quick)
        if not args.quick and args.network != "modular":
            train_ordinary(config)
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Networks that had finished are saved.") from None
    except FloatingPointError as error:
        raise SystemExit(f"\nStopped: {error}") from None


if __name__ == "__main__":
    main()
