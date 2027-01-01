"""Train the switch on streams of values and save it in data/.

python train.py --quick     short check that learning starts; saves nothing
python train.py             full training
python train.py --seed 1    full training from other starting weights
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from blocks import build_switch

from tasks import ValueStreamTask
from training import HeldValueLoss, Trainer, TrainingConfig, held_value_scorer, train_to_target

HERE = Path(__file__).parent
DATA = HERE / "data"
PROGRESS_TRIALS = 500
QUICK_UPDATES = 400
QUICK_ACCURACY = 0.7


def build_task(longest_gap: int, config: dict) -> ValueStreamTask:
    return ValueStreamTask(
        num_values=config["values_per_trial"],
        gap_range=(config["shortest_gap"], longest_gap),
        settle_steps=config["settle_steps"],
    )


def build_trainer(config: dict) -> Trainer:
    torch.manual_seed(config["seeds"]["weights"])
    return Trainer(
        model=build_switch(config["switch"], outputs=2),
        task=build_task(config["longest_gaps"][0], config),
        loss=HeldValueLoss(**config["reading"]),
        config=TrainingConfig(**config["training"]),
        generator=torch.Generator().manual_seed(config["seeds"]["training_trials"]),
    )


def train_stage(trainer: Trainer, updates: int, config: dict) -> tuple[list[float], float]:
    generator = torch.Generator().manual_seed(config["seeds"]["progress_trials"])
    return train_to_target(
        trainer,
        trainer.task.sample(PROGRESS_TRIALS, generator),
        held_value_scorer(**config["reading"]),
        config["target_accuracy"],
        updates,
    )


def quick_check(config: dict) -> None:
    trainer = build_trainer(config)
    print(f"Quick check: gaps up to {config['longest_gaps'][0]} steps")
    _, accuracy = train_stage(trainer, QUICK_UPDATES, config)
    if accuracy >= QUICK_ACCURACY:
        print("\nLearning has started. Run the full training: remove --quick.")
    else:
        print("\nLearning has not started. Do not run the full training yet.")
        print("Copy this output into the chat.")


def full_training(config: dict) -> None:
    trainer, losses = build_trainer(config), {}
    seed = config["seeds"]["weights"]
    for longest in config["longest_gaps"]:
        print(f"\nGaps up to {longest} steps, seed {seed}")
        trainer.task = build_task(longest, config)
        losses[f"gap_{longest}"], accuracy = train_stage(
            trainer, config["training"]["updates"], config
        )
        if accuracy < config["lowest_accuracy"]:
            print("The switch has not learned this gap, so longer gaps are skipped.")
            break

    DATA.mkdir(exist_ok=True)
    torch.save(trainer.model.state_dict(), DATA / "switch.pt")
    np.savez(DATA / "losses.npz", **losses)
    (DATA / "settings.yaml").write_text(yaml.safe_dump(config))
    print(f"\nSaved the switch in {DATA}")
    if accuracy < config["target_accuracy"]:
        print(f"WARNING: the best accuracy was {100 * accuracy:.1f}%, below the target of")
        print(f"{100 * config['target_accuracy']:.1f}%. You can still evaluate and plot.")
        print(f"To try other starting weights: python {__file__} --seed {seed + 1}")


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    parser = argparse.ArgumentParser(description="Train the switch of experiment 07.")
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
