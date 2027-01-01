"""Train the turn-taker and save it in data/. The pattern blocks are not trained.

python train.py --quick     short check that learning starts; saves nothing
python train.py             full training
python train.py --seed 1    full training from other starting weights
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from library import build_turn_taker
from tasks.memory import TurnTask
from training import HeldValueLoss, Trainer, TrainingConfig, held_value_scorer, train_to_target

HERE = Path(__file__).parent
DATA = HERE / "data"
PROGRESS_TRIALS = 500
QUICK_STAGES = 2
QUICK_UPDATES = 600
QUICK_ACCURACY = 0.9  # never returning to the first turn stays well below this


def build_task(stage: dict, config: dict) -> TurnTask:
    return TurnTask(
        num_signals=stage["signals"],
        gap_range=(config["shortest_gap"], stage["longest_gap"]),
        kept_steps=config["kept_steps"],
        settle_steps=config["settle_steps"],
        silence_probability=stage["silence"],
    )


def build_trainer(config: dict) -> Trainer:
    first = config["stages"][0]
    torch.manual_seed(config["seeds"]["weights"])
    return Trainer(
        model=build_turn_taker(config["turn_taker"]),
        task=build_task(first, config),
        loss=HeldValueLoss(**config["reading"]),
        config=TrainingConfig(
            updates=first["updates"], learning_rate=first["learning_rate"], **config["training"]
        ),
        generator=torch.Generator().manual_seed(config["seeds"]["training_trials"]),
    )


def train_stages(
    trainer: Trainer, stages: list[dict], config: dict, most_updates: int | None = None
) -> tuple[dict[str, list[float]], float, bool]:
    """Returns the losses of each stage, the last accuracy, and whether all stages ran."""
    losses = {}
    for number, stage in enumerate(stages, start=1):
        name = f"{stage['signals']} signals, gaps up to {stage['longest_gap']}"
        print(f"\nStage {number} of {len(stages)}: {name}")
        trainer.task = build_task(stage, config)
        trainer.set_learning_rate(stage["learning_rate"])
        generator = torch.Generator().manual_seed(config["seeds"]["progress_trials"])
        losses[f"stage_{number}"], accuracy = train_to_target(
            trainer,
            trainer.task.sample(PROGRESS_TRIALS, generator),
            held_value_scorer(**config["reading"]),
            stage["target"],
            min(stage["updates"], most_updates or stage["updates"]),
        )
        if accuracy < config["lowest_accuracy"]:
            return losses, accuracy, False
    return losses, accuracy, True


def quick_check(config: dict) -> None:
    stages = config["stages"][:QUICK_STAGES]
    _, accuracy, finished = train_stages(build_trainer(config), stages, config, QUICK_UPDATES)
    if finished and accuracy >= QUICK_ACCURACY:
        print("\nLearning has started. Run the full training: remove --quick.")
    else:
        print("\nThe turn-taker has not learned to take turns. Do not run the full training yet.")
        print("Copy this output into the chat.")


def full_training(config: dict) -> None:
    trainer, seed = build_trainer(config), config["seeds"]["weights"]
    losses, accuracy, finished = train_stages(trainer, config["stages"], config)
    DATA.mkdir(exist_ok=True)
    torch.save(trainer.model.state_dict(), DATA / "turn_taker.pt")
    np.savez(DATA / "losses.npz", **losses)
    (DATA / "settings.yaml").write_text(yaml.safe_dump(config))
    print(f"\nSaved the turn-taker in {DATA}")
    if not finished:
        print(f"WARNING: stage {len(losses)} was not learned, so later stages were skipped.")
    print(f"Best accuracy in the last stage: {100 * accuracy:.2f}%")
    if accuracy < config["good_accuracy"]:
        print(f"WARNING: this is below {100 * config['good_accuracy']:.1f}%.")
        print(f"To try other starting weights: python {__file__} --seed {seed + 1}")


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    parser = argparse.ArgumentParser(description="Train the turn-taker of experiment 09.")
    parser.add_argument("--quick", action="store_true", help="short check, saves nothing")
    parser.add_argument("--seed", type=int, help="replaces seeds.weights from config.yaml")
    args = parser.parse_args()
    if args.seed is not None:
        config["seeds"]["weights"] = args.seed
    try:
        quick_check(config) if args.quick else full_training(config)
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Nothing was saved.") from None
    except FloatingPointError as error:
        raise SystemExit(f"\nStopped: {error}") from None


if __name__ == "__main__":
    main()
