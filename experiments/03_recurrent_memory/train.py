"""Train the networks on gradually longer gaps and save them under data/.

python train.py                            both networks
python train.py --memory loop              one network
python train.py --memory loop --seed 1     one network from other starting weights
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from network import build_network

from modsnn.networks import Network
from tasks import Batch
from tasks.memory import SpikeOrderTask
from training import SpikeCountLoss, Trainer, TrainingConfig, evaluate

HERE = Path(__file__).parent
REPORT_EVERY = 100
PROGRESS_TRIALS = 300
LEARNED_ACCURACY = 0.75


def build_task(gap: int, config: dict) -> SpikeOrderTask:
    return SpikeOrderTask(gap, config["lead_steps"], tail_steps=config["tail_steps"])


def progress_trials(task: SpikeOrderTask, config: dict) -> Batch:
    generator = torch.Generator().manual_seed(config["seeds"]["progress_trials"])
    return task.sample(PROGRESS_TRIALS, generator)


def train_stage(trainer: Trainer, trials: Batch) -> list[float]:
    """Train on the trainer's current task, reporting progress."""
    updates, losses, start = trainer.config.updates, [], time.time()
    for update in range(1, updates + 1):
        losses.append(trainer.update())
        if update % REPORT_EVERY == 0 or update == updates:
            result = evaluate(trainer.model, trials)
            print(
                f"  update {update}/{updates}  loss {np.mean(losses[-REPORT_EVERY:]):.3f}  "
                f"accuracy {100 * result.accuracy:.0f}%  "
                f"output spikes {result.spikes_per_trial:.1f}  {time.time() - start:.0f} s",
                flush=True,
            )
    return losses


def warn_if_not_learned(trainer: Trainer, trials: Batch, memory: str, seed: int) -> None:
    result = evaluate(trainer.model, trials)
    if result.accuracy >= LEARNED_ACCURACY:
        return
    if result.spikes_per_trial < 0.1:
        print("  WARNING: the output neurons are silent, so they can no longer learn.")
    else:
        print("  WARNING: this gap was not learned.")
    if memory == "loop":
        print(f"  To try other starting weights: python {__file__} --memory loop --seed {seed + 1}")


def save(network: Network, losses: list[float], memory: str, gap: int, config: dict) -> None:
    folder = HERE / "data" / f"{memory}_gap{gap}"
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(network.state_dict(), folder / "weights.pt")
    np.save(folder / "losses.npy", losses)
    (folder / "settings.yaml").write_text(yaml.safe_dump({"memory": memory, "gap": gap, **config}))
    print(f"  Saved {folder}")


def train(memory: str, config: dict) -> None:
    """Train one network through every gap in turn, keeping what it has learned."""
    seed = config["seeds"]["weights"]
    torch.manual_seed(seed)
    task = build_task(config["training_gaps"][0], config)
    network = build_network(memory, task.in_size, task.out_size, config["network"])
    trainer = Trainer(
        model=network,
        task=task,
        loss=SpikeCountLoss(),
        config=TrainingConfig(**config["training"]),
        generator=torch.Generator().manual_seed(config["seeds"]["training_trials"]),
    )
    for gap in config["training_gaps"]:
        print(f"\n{memory}, gap {gap}, seed {seed}")
        trainer.task = build_task(gap, config)
        trials = progress_trials(trainer.task, config)
        losses = train_stage(trainer, trials)
        warn_if_not_learned(trainer, trials, memory, seed)
        if gap in config["gaps"]:
            save(network, losses, memory, gap, config)


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    parser = argparse.ArgumentParser(description="Train the networks of experiment 03.")
    parser.add_argument("--memory", choices=config["memories"])
    parser.add_argument("--seed", type=int, help="replaces seeds.weights from config.yaml")
    args = parser.parse_args()
    if args.seed is not None:
        config["seeds"]["weights"] = args.seed
    skipped = set(config["gaps"]) - set(config["training_gaps"])
    if skipped:
        raise SystemExit(f"config.yaml: add {sorted(skipped)} to training_gaps.")

    try:
        for memory in [args.memory] if args.memory else config["memories"]:
            train(memory, config)
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Gaps that had finished are saved.") from None
    except FloatingPointError as error:
        raise SystemExit(f"\nStopped: {error}") from None


if __name__ == "__main__":
    main()
