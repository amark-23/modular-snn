import torch

from modsnn.neurons import LIFNeuron
from tasks import Batch
from training import evaluate


def test_only_the_response_period_is_scored():
    inputs = torch.zeros(4, 1, 2)
    inputs[:2, 0, 0] = 1.0  # neuron 0 spikes twice, before the response period
    inputs[3, 0, 1] = 1.0  # neuron 1 spikes once, within it
    batch = Batch(inputs, labels=torch.tensor([1]), response_start=2)

    result = evaluate(LIFNeuron(size=2), batch)

    assert result.accuracy == 1.0
    assert result.spikes_per_trial == 1.0
