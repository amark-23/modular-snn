# The leaky integrate-and-fire neuron

A LIF neuron stores one number, its membrane potential `V`. Input raises it, a leak pulls it back towards zero, and reaching the threshold `θ` produces a spike.

![Signal flow through a LIF neuron in one time step](../diagrams/lif_neuron.svg)

The teal path is the memory: what remains after the reset leaks and is added to the next input. The coral path is the reset, which acts only when the neuron spikes.

## Parameters

| Parameter | Meaning |
|---|---|
| `time_constant` (τ) | Steps for `V` to fall to about 37% without input. Sets how long the neuron remembers. |
| `threshold` (θ) | Potential at which the neuron spikes. |
| `full_reset` | Off: a spike subtracts θ, and the remainder stays. On: a spike returns `V` to zero. |

The leak per step is `decay = exp(−1/τ)`.

## Minimum current

Under a constant input `I`, the potential settles at `I / (1 − decay)`. The neuron can only spike if that level reaches the threshold:

```
I_min = θ · (1 − decay)
```

`LIFNeuron.minimum_current` returns this value.

## Training

A spike is a hard step, so its true gradient is zero almost everywhere. Training uses a surrogate: the forward pass keeps the step, and the backward pass substitutes a smooth curve that peaks at the threshold.

```mermaid
flowchart LR
    V["V − θ"] -->|forward: hard step| S[Spike] --> L[Loss]
    L -.->|backward: smooth curve| V
```

`FastSigmoid` uses the gradient `1 / (1 + slope · |V − θ|)²`.

## See it run

[Experiment 01](../../experiments/01_single_neuron/README.md)
