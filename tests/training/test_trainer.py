import torch

from modsnn.modules import FeedforwardModule
from modsnn.neurons import LIFNeuron
from tasks.memory import SpikeOrderTask
from training import SpikeCountLoss, Trainer, TrainingConfig, evaluate


def build(updates: int) -> Trainer:
    torch.manual_seed(0)
    task = SpikeOrderTask(gap=5, lead_steps=40)
    return Trainer(
        model=FeedforwardModule(task.in_size, LIFNeuron(task.out_size)),
        task=task,
        loss=SpikeCountLoss(),
        config=TrainingConfig(updates=updates, batch_size=64, learning_rate=0.01),
        generator=torch.Generator().manual_seed(0),
    )


def test_training_beats_guessing_on_a_short_gap():
    trainer = build(updates=200)
    test_batch = trainer.task.sample(500, torch.Generator().manual_seed(1))

    trainer.train()

    assert evaluate(trainer.model, test_batch).accuracy > 0.8


def test_frozen_parameters_do_not_change():
    trainer = build(updates=3)
    trainer.model.synapses.bias.requires_grad_(False)
    before = trainer.model.synapses.bias.clone()

    trainer.train()

    assert torch.equal(trainer.model.synapses.bias, before)


def test_same_seeds_give_same_losses():
    assert build(updates=3).train() == build(updates=3).train()
