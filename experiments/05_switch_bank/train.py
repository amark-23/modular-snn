"""Train one switch on gradually longer waits and save it in data/.

python train.py --quick     short check that learning starts; saves nothing
python train.py             full training
python train.py --seed 1    full training from other starting weights
"""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from blocks import build_switch
from task import build_task

from training import PatternLoss, Trainer, TrainingConfig, evaluate_pattern

HERE = Path(__file__).parent
DATA = HERE / "data"
REPORT_EVERY = 100
PROGRESS_TRIALS = 2000
QUICK_UPDATES = 300
QUICK_ACCURACY = 0.8


def build_trainer(config: dict) -> Trainer:
    torch.manual_seed(config["seeds"]["weights"])
    task = build_task(1, (config["shortest_wait"], config["longest_waits"][0]), config)
    return Trainer(
        model=build_switch(task, config["switch"]),
        task=task,
        loss=PatternLoss(config["spike_threshold"]),
        config=TrainingConfig(**config["training"]),
        generator=torch.Generator().manual_seed(config["seeds"]["training_trials"]),
    )


def train_stage(
    trainer: Trainer, updates: int, config: dict, stop_at_target: bool
) -> tuple[list[float], float]:
    """Train and leave the model with its best weights. Returns losses and best accuracy."""
    generator = torch.Generator().manual_seed(config["seeds"]["progress_trials"])
    trials = trainer.task.sample(PROGRESS_TRIALS, generator)
    losses, best, best_weights, start = [], -1.0, None, time.time()
    for update in range(1, updates + 1):
        losses.append(trainer.update())
        if update % REPORT_EVERY == 0 or update == updates:
            result = evaluate_pattern(trainer.model, trials, config["spike_threshold"])
            if result.pattern_accuracy > best:
                best = result.pattern_accuracy
                best_weights = copy.deepcopy(trainer.model.state_dict())
            print(
                f"  update {update:4}  loss {np.mean(losses[-REPORT_EVERY:]):.3f}  "
                f"correct {100 * result.pattern_accuracy:5.1f}%  (best {100 * best:.1f}%)  "
                f"output spikes {result.spikes_per_trial:4.1f}  {time.time() - start:.0f} s",
                flush=True,
            )
            if stop_at_target and best >= config["target_accuracy"]:
                break
    trainer.model.load_state_dict(best_weights)
    return losses, best


def quick_check(config: dict) -> None:
    trainer = build_trainer(config)
    print(f"Quick check: one switch, waits up to {config['longest_waits'][0]} steps")
    _, accuracy = train_stage(trainer, QUICK_UPDATES, config, stop_at_target=True)
    if accuracy >= QUICK_ACCURACY:
        print("\nLearning has started. Run the full training: remove --quick.")
    else:
        print("\nLearning has not started (guessing is 50%). Do not run the full training yet.")
        print("Copy this output into the chat.")


def full_training(config: dict) -> None:
    trainer, losses = build_trainer(config), {}
    seed, last = config["seeds"]["weights"], config["longest_waits"][-1]
    for longest in config["longest_waits"]:
        print(f"\nOne switch, waits up to {longest} steps, seed {seed}")
        trainer.task = build_task(1, (config["shortest_wait"], longest), config)
        losses[f"wait_{longest}"], accuracy = train_stage(
            trainer, config["training"]["updates"], config, stop_at_target=longest != last
        )

    DATA.mkdir(exist_ok=True)
    torch.save(trainer.model.state_dict(), DATA / "switch.pt")
    np.savez(DATA / "losses.npz", **losses)
    (DATA / "settings.yaml").write_text(yaml.safe_dump(config))
    print(f"\nSaved the switch in {DATA}")
    if accuracy < config["target_accuracy"]:
        print(f"WARNING: the best accuracy was {100 * accuracy:.1f}%, below the target of")
        print(f"{100 * config['target_accuracy']:.1f}%. Large banks will make mistakes. You can")
        print("still evaluate and plot. To try other starting weights:")
        print(f"  python {__file__} --seed {seed + 1}")


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    parser = argparse.ArgumentParser(description="Train the switch of experiment 05.")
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
