"""Train the comparator on streams of one group and save it in data/.

python train.py --quick     short check that learning starts; saves nothing
python train.py             full training
python train.py --seed 1    full training from other starting weights
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from blocks import build_unit

from library import CHANNELS
from tasks.memory import PatternStreamTask
from training import HeldValueLoss, Trainer, TrainingConfig, held_value_scorer, train_to_target

HERE = Path(__file__).parent
DATA = HERE / "data"
PROGRESS_TRIALS = 1000
QUICK_UPDATES = 400
QUICK_ACCURACY = 0.75  # staying quiet all the time gives about 0.63


def train(config: dict, quick: bool) -> None:
    seed = config["seeds"]["weights"]
    torch.manual_seed(seed)
    task = PatternStreamTask(
        num_groups=1,
        num_patterns=config["patterns_per_trial"],
        gap_range=tuple(config["gap_range"]),
        answer_steps=config["answer_steps"],
        channels_per_group=CHANNELS,
    )
    reading = {"window": config["answer_steps"], "threshold": config["spike_threshold"]}
    trainer = Trainer(
        model=build_unit(config),
        task=task,
        loss=HeldValueLoss(**reading, sharpness=1.0),
        config=TrainingConfig(**config["training"]),
        generator=torch.Generator().manual_seed(config["seeds"]["training_trials"]),
    )
    print(f"Comparator for one group, with the frozen switch, seed {seed}")
    losses, accuracy = train_to_target(
        trainer,
        task.sample(
            PROGRESS_TRIALS, torch.Generator().manual_seed(config["seeds"]["progress_trials"])
        ),
        held_value_scorer(**reading),
        config["target_accuracy"],
        QUICK_UPDATES if quick else config["training"]["updates"],
    )
    if quick:
        if accuracy >= QUICK_ACCURACY:
            print("\nLearning has started. Run the full training: remove --quick.")
        else:
            print("\nLearning has not started. Do not run the full training yet.")
            print("Copy this output into the chat.")
        return

    DATA.mkdir(exist_ok=True)
    torch.save(trainer.model.comparator.state_dict(), DATA / "comparator.pt")
    np.save(DATA / "losses.npy", losses)
    (DATA / "settings.yaml").write_text(yaml.safe_dump(config))
    print(f"\nSaved the comparator in {DATA}")
    if accuracy < config["target_accuracy"]:
        print(f"WARNING: the best accuracy was {100 * accuracy:.1f}%, below the target of")
        print(f"{100 * config['target_accuracy']:.1f}%. You can still evaluate and plot.")
        print(f"To try other starting weights: python {__file__} --seed {seed + 1}")


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    parser = argparse.ArgumentParser(description="Train the comparator of experiment 08.")
    parser.add_argument("--quick", action="store_true", help="short check, saves nothing")
    parser.add_argument("--seed", type=int, help="replaces seeds.weights from config.yaml")
    args = parser.parse_args()
    if args.seed is not None:
        config["seeds"]["weights"] = args.seed
    try:
        train(config, args.quick)
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Nothing was saved.") from None
    except FloatingPointError as error:
        raise SystemExit(f"\nStopped: {error}") from None


if __name__ == "__main__":
    main()
