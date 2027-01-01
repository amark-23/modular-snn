"""Train the memory block on gradually longer waits and save it in data/.

python train.py --quick     short check that learning starts; saves nothing
python train.py             full training
python train.py --seed 1    full training from other starting weights
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from network import build_memory
from task import build_task

from tasks import Batch
from training import PatternLoss, Trainer, TrainingConfig, evaluate_pattern

HERE = Path(__file__).parent
DATA = HERE / "data"
REPORT_EVERY = 100
PROGRESS_TRIALS = 500
QUICK_UPDATES = 400
QUICK_OUTPUT_ACCURACY = 0.7


def build_trainer(config: dict) -> Trainer:
    torch.manual_seed(config["seeds"]["weights"])
    task = build_task("trained", (config["shortest_wait"], config["longest_waits"][0]), config)
    return Trainer(
        model=build_memory(task.in_size, task.out_size, config["network"]),
        task=task,
        loss=PatternLoss(config["spike_threshold"]),
        config=TrainingConfig(**config["training"]),
        generator=torch.Generator().manual_seed(config["seeds"]["training_trials"]),
    )


def progress_trials(trainer: Trainer, config: dict) -> Batch:
    generator = torch.Generator().manual_seed(config["seeds"]["progress_trials"])
    return trainer.task.sample(PROGRESS_TRIALS, generator)


def train_stage(trainer: Trainer, updates: int, config: dict) -> tuple[list[float], float, float]:
    """Train until the target is reached. Returns losses, pattern accuracy and output accuracy."""
    trials = progress_trials(trainer, config)
    losses, start = [], time.time()
    for update in range(1, updates + 1):
        losses.append(trainer.update())
        if update % REPORT_EVERY == 0 or update == updates:
            result = evaluate_pattern(trainer.model, trials, config["spike_threshold"])
            print(
                f"  update {update:4}  loss {np.mean(losses[-REPORT_EVERY:]):.3f}  "
                f"single groups {100 * result.output_accuracy:3.0f}%  "
                f"whole pattern {100 * result.pattern_accuracy:3.0f}%  "
                f"output spikes {result.spikes_per_trial:4.1f}  {time.time() - start:.0f} s",
                flush=True,
            )
            if result.pattern_accuracy >= config["target_accuracy"]:
                break
    return losses, result.pattern_accuracy, result.output_accuracy


def quick_check(config: dict) -> None:
    trainer = build_trainer(config)
    print(f"Quick check: waits up to {config['longest_waits'][0]} steps")
    _, _, output_accuracy = train_stage(trainer, QUICK_UPDATES, config)
    if output_accuracy >= QUICK_OUTPUT_ACCURACY:
        print("\nLearning has started. Run the full training: remove --quick.")
    else:
        print("\nLearning has not started (guessing is 50% for single groups). Do not run the full")
        print("training yet. Copy this output into the chat.")


def full_training(config: dict) -> None:
    trainer, losses = build_trainer(config), {}
    seed = config["seeds"]["weights"]
    reached = True
    for longest in config["longest_waits"]:
        print(f"\nWaits up to {longest} steps, seed {seed}")
        trainer.task = build_task("trained", (config["shortest_wait"], longest), config)
        stage_losses, accuracy, _ = train_stage(trainer, config["training"]["updates"], config)
        losses[f"wait_{longest}"] = stage_losses
        if accuracy < config["target_accuracy"]:
            reached = False
            break

    DATA.mkdir(exist_ok=True)
    torch.save(trainer.model.state_dict(), DATA / "weights.pt")
    np.savez(DATA / "losses.npz", **losses)
    (DATA / "settings.yaml").write_text(yaml.safe_dump(config))
    print(f"\nSaved the memory block in {DATA}")
    if not reached:
        print(
            f"WARNING: the target was not reached for waits up to {longest}, so longer waits were"
        )
        print("skipped. You can still evaluate and plot. To try other starting weights:")
        print(f"  python {__file__} --seed {seed + 1}")


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    parser = argparse.ArgumentParser(description="Train the memory block of experiment 04.")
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
