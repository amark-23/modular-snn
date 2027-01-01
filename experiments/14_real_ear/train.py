"""Train every version of the ear and save each in data/.

python train.py --quick                  short check with a time estimate; saves nothing
python train.py                          train every version
python train.py --version one_group      train one version
python train.py --seed 1                 other starting weights
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sounds import Sounds, split_training

from library import build_ear
from tasks.audio import SpokenWordTask, VoiceChanges
from training import CodeDistanceLoss, Trainer, TrainingConfig, code_scorer, train_to_target

HERE = Path(__file__).parent
DATA = HERE / "data"
QUICK_UPDATES = 300
QUICK_REPORT_EVERY = 100
QUICK_SCORE = 0.6  # codes that are all alike, or all different, give 0.5
DEAF = 0.5  # spikes per neuron and recording


def build_trainer(version: dict, sounds: Sounds, config: dict) -> Trainer:
    seeds = config["seeds"]
    torch.manual_seed(seeds["weights"])
    ear = build_ear(config["ear"], version["groups"])
    generator = torch.Generator().manual_seed(seeds["strengths"])
    some = torch.randperm(len(sounds.spikes), generator=generator)[: config["strength_recordings"]]
    ear.match_strengths(sounds.spikes[some], config["input_level"])
    first = config["stages"][0]
    return Trainer(
        model=ear,
        task=SpokenWordTask(
            sounds.spikes,
            sounds.words,
            digits=config["ear"]["digits"],
            words_per_batch=config["words_per_batch"],
            changes=VoiceChanges(**config["voice_changes"]) if version["voice_changes"] else None,
        ),
        loss=CodeDistanceLoss(**config["loss"]),
        config=TrainingConfig(
            updates=first["updates"], learning_rate=first["learning_rate"], **config["training"]
        ),
        generator=torch.Generator().manual_seed(seeds["training_batches"]),
    )


def train_stage(
    trainer: Trainer, validation: Sounds, stage: dict, config: dict
) -> tuple[list[float], float]:
    """Returns the losses, and the share of correct pairs of the validation voices."""
    trials = SpokenWordTask(
        validation.spikes, validation.words, config["ear"]["digits"], config["words_per_batch"]
    ).every_recording()
    trainer.set_learning_rate(stage["learning_rate"])
    return train_to_target(
        trainer,
        trials,
        code_scorer(validation.voices, config["port_limit"]),
        config["target"],
        stage["updates"],
        config["report_every"],
        keep_best=False,
    )


def warn_if_deaf(trainer: Trainer, validation: Sounds) -> None:
    heard = trainer.model.hear(validation.spikes.transpose(0, 1))
    if heard.spikes_per_neuron < DEAF:
        print("WARNING: the listeners hardly spike. Raise input_level in config.yaml.")


def quick_check(names: list[str], training: Sounds, validation: Sounds, config: dict) -> None:
    trainer = build_trainer(config["versions"][names[0]], training, config)
    print(f"\nShort check with {names[0]}")
    start = time.time()
    stage = config["stages"][0] | {"updates": QUICK_UPDATES}
    quick_config = config | {"report_every": QUICK_REPORT_EVERY}
    _, score = train_stage(trainer, validation, stage, quick_config)
    seconds = (time.time() - start) / QUICK_UPDATES
    warn_if_deaf(trainer, validation)
    total = seconds * sum(stage["updates"] for stage in config["stages"]) / 60
    print(f"\nFull training takes at most about {total:.0f} minutes per version.")
    print(f"That is {total * len(names):.0f} minutes for {', '.join(names)}.")
    if score >= QUICK_SCORE:
        print("Learning has started. Run the full training: remove --quick.")
    else:
        print("The ear has not started to learn. Do not run the full training yet.")
        print("Copy this output into the chat.")


def full_training(name: str, training: Sounds, validation: Sounds, config: dict) -> None:
    print(f"\n=== {name} ===")
    trainer = build_trainer(config["versions"][name], training, config)
    losses = {}
    for number, stage in enumerate(config["stages"], start=1):
        print(f"\nStage {number} of {len(config['stages'])}")
        losses[f"stage_{number}"], score = train_stage(trainer, validation, stage, config)
    warn_if_deaf(trainer, validation)
    DATA.mkdir(exist_ok=True)
    torch.save(trainer.model.state_dict(), DATA / f"{name}.pt")
    np.savez(DATA / f"{name}_losses.npz", **losses)
    (DATA / f"{name}_settings.yaml").write_text(yaml.safe_dump(config))
    print(f"\nSaved {name}. Correct pairs of the validation voices: {100 * score:.1f}%")


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    parser = argparse.ArgumentParser(description="Train the ears of experiment 14.")
    parser.add_argument("--quick", action="store_true", help="short check, saves nothing")
    parser.add_argument("--version", choices=list(config["versions"]), help="only this version")
    parser.add_argument("--seed", type=int, help="replaces seeds.weights from config.yaml")
    args = parser.parse_args()
    if args.seed is not None:
        config["seeds"]["weights"] = args.seed
    names = [args.version] if args.version else list(config["versions"])
    training, validation = split_training(config["steps"], config["validation_voices"])
    print(f"Training voices {training.voice_numbers()}, {len(training.spikes)} recordings")
    print(f"Validation voices {validation.voice_numbers()}, {len(validation.spikes)} recordings")
    try:
        if args.quick:
            quick_check(names, training, validation, config)
            return
        for name in names:
            full_training(name, training, validation, config)
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Versions that had finished are saved.") from None
    except FloatingPointError as error:
        raise SystemExit(f"\nStopped: {error}") from None


if __name__ == "__main__":
    main()
