# The spiking module

A module turns a set of input spike trains into a set of output spike trains. `FeedforwardModule` is the simplest one: a layer of trainable synapses feeding a population of [LIF neurons](lif_neuron.md).

![Input spikes, synapses, LIF neurons and output spikes of a feedforward module](../diagrams/feedforward_module.svg)

## One time step

1. Each neuron receives a current: the weighted sum of the input spikes, plus a bias.
2. Each neuron leaks, adds its current, and spikes if it reaches the threshold.
3. The spikes leave the module, and the membrane potentials carry over to the next step.

## What is trained

| Part | Trainable |
|---|---|
| Synaptic weights and biases | Yes, until `freeze()` is called |
| Time constant and threshold | No, set when the neuron is created |

## Memory

The neurons in this module have no connections to each other, so its only memory is the membrane potential, which fades at a rate set by the time constant.

## Adding a loop

`RecurrentModule` has the same synapses and neurons, plus trainable connections from every neuron to every neuron. Spikes return to the population one step later.

```mermaid
flowchart LR
    I[Input spikes] --> S[Synapses] --> N((LIF neurons)) --> O[Output spikes]
    N -->|one step later| L[Loop weights] --> N
```

Neurons that excite each other can keep spiking after the input has ended. The memory is then the circulating activity, and it can outlast the time constant of every neuron in the loop. `cut_loop()` removes these connections from a trained module, which shows how much it relied on them.
