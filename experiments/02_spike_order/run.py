"""Train one module per time constant and gap. Saves results, loss curves, weights and examples."""

import csv
from pathlib import Path

import numpy as np
import torch
import yaml

from modsnn.core import simulate
from modsnn.modules import FeedforwardModule
from modsnn.neurons import FastSigmoid, LIFNeuron
from tasks import Batch
from tasks.memory import SpikeOrderTask
from training import SpikeCountLoss, Trainer, TrainingConfig, evaluate

HERE = Path(__file__).parent
DATA = HERE / "data"


def train_module(time_constant: int, task: SpikeOrderTask, config: dict) -> tuple:
    torch.manual_seed(config["seeds"]["weights"])
    neuron = LIFNeuron(
        size=task.out_size,
        time_constant=time_constant,
        spike_function=FastSigmoid(config["surrogate_slope"]),
    )
    module = FeedforwardModule(task.in_size, neuron)
    trainer = Trainer(
        model=module,
        task=task,
        loss=SpikeCountLoss(),
        config=TrainingConfig(**config["training"]),
        generator=torch.Generator().manual_seed(config["seeds"]["training_trials"]),
    )
    return module, trainer.train()


def sample_test_trials(task: SpikeOrderTask, config: dict) -> Batch:
    generator = torch.Generator().manual_seed(config["seeds"]["test_trials"])
    return task.sample(config["test_trials"], generator)


@torch.no_grad()
def save_examples(module: FeedforwardModule, batch: Batch) -> None:
    """Save the first test trial of each class with the module's response."""
    picks = [int((batch.labels == label).nonzero()[0]) for label in (0, 1)]
    inputs = batch.inputs[:, picks]
    recording = simulate(module, inputs)
    np.savez(
        DATA / "examples.npz",
        inputs=inputs.numpy(),
        membrane=torch.stack(recording.states).numpy(),
        spikes=recording.spikes.numpy(),
    )


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    (DATA / "weights").mkdir(parents=True, exist_ok=True)
    rows, losses = [], {}

    for time_constant in config["time_constants"]:
        for gap in config["gaps"]:
            task = SpikeOrderTask(gap, config["lead_steps"])
            module, history = train_module(time_constant, task, config)
            test_batch = sample_test_trials(task, config)
            result = evaluate(module, test_batch)
            shifted_task = SpikeOrderTask(gap, config["longer_lead_steps"])
            shifted = evaluate(module, sample_test_trials(shifted_task, config))

            name = f"tau{time_constant}_gap{gap}"
            losses[name] = history
            torch.save(module.state_dict(), DATA / "weights" / f"{name}.pt")
            rows.append(
                {
                    "time_constant": time_constant,
                    "gap": gap,
                    "accuracy": result.accuracy,
                    "accuracy_longer_lead": shifted.accuracy,
                    "spikes_per_trial": result.spikes_per_trial,
                }
            )
            print(
                f"{name}: accuracy {result.accuracy:.3f}, longer lead {shifted.accuracy:.3f}",
                flush=True,
            )
            if config["example"] == {"time_constant": time_constant, "gap": gap}:
                save_examples(module, test_batch)

    np.savez(DATA / "losses.npz", **losses)
    with open(DATA / "results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
