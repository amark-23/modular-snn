# 03 · Recurrent memory

Can a loop remember for longer than the neurons in it?

## Design

The task is the one from [experiment 02](../02_spike_order/README.md): report which of two bursts came first. Every neuron has a time constant of 5, which alone fails at a gap of 80.

```mermaid
flowchart LR
    I[Groups A and B] --> M["Memory module<br/>32 neurons"] --> A["Answer module<br/>2 neurons"] --> R[A first or B first]
    M -->|loop| M
```

| Condition | Network |
|---|---|
| With loop | `RecurrentModule` connected to `FeedforwardModule` |
| Without loop | The same neurons, with no connections between memory neurons |
| Loop cut | The trained loop network with its loop weights set to zero |

Each of the first two is one network trained on gradually longer gaps, keeping what it has learned at each stage. It is saved and tested at gaps 5, 20 and 80, and the final network is also tested at gap 160.

```mermaid
flowchart LR
    A[Gap 5] --> B[Gap 10] --> C[Gap 20] --> D[Gap 40] --> E[Gap 80] -.->|test only| F[Gap 160]
```

## What each outcome would mean

| Observation | Meaning |
|---|---|
| Loop succeeds at 80, no loop fails | Extra neurons alone do not provide the memory |
| Cutting the loop removes the ability | The memory is in the loop |
| Loop also succeeds at 160 | The activity sustains itself instead of fading slowly |
| Accuracy falls with the longer lead-in | The network is using the trial start as a clock |

## Controls

| Shortcut | Control |
|---|---|
| Time since the trial began | 100-step lead-in, then a test with 400 steps |
| Time until the trial ends | 100-step tail after the last burst |

The tail matters because the answer is a spike count. If trials end soon after the second burst, the response to that burst is cut short, and the first burst simply produces more spikes. That gives the order away without any memory.

## Run

From the repository root:

```bash
python experiments/03_recurrent_memory/train.py
python experiments/03_recurrent_memory/evaluate.py
python experiments/03_recurrent_memory/plot.py
```

Add `--memory loop` to `train.py` to train only the network with the loop.

## Training notes

- **Gradual gaps.** Trained directly on gap 80 with a 100-step tail, both networks fell silent, and silent neurons cannot learn. Starting from a short gap gives every later stage a network that already works.
- **Silence.** `train.py` reports the output spikes per trial and warns when they vanish. Accuracy near 50% from a silent network is a training failure and says nothing about memory.
- **Gradient limit.** Gradients are limited to a norm of 1, because loops can produce sudden large updates.

## Results

![Accuracy against gap for each condition](figures/accuracy.png)

| Condition | Gap 5 | Gap 20 | Gap 80 | Gap 160, not trained |
|---|---|---|---|---|
| With loop | 99.9% | 99.9% | 99.9% | 99.8% |
| Loop cut | 86.6% | 51.8% | 48.7% | 47.4% |
| Without loop | 99.9% | 96.3% | silent | silent |

Accuracy of the loop network changes by less than 1 point with the longer lead-in.

### How the memory works

![Chance of firing for each memory neuron, averaged over trials of each order](figures/average_activity.png)

Each row is one neuron, averaged over about 1000 trials of each order at gap 80.

After burst B, a small group of neurons keep each other firing. This group decides how the network treats burst A:

| | Group when A arrives | Spikes from answer neuron A | Spikes from answer neuron B |
|---|---|---|---|
| A first | Off in every trial | 20.1 | 5.6 |
| B first | On in every trial | 0.01 | 7.1 |

If the group is off, burst A produces a long response that outweighs the later answer to B. If it is on, burst A is ignored and the answer to B stands. The answer is the neuron with more spikes.

The group sometimes turns on after burst A as well, in 21% of trials. This does no harm, because answer A has already been given.

Without the loop, neurons respond to each burst for a few steps and nothing remains during the gap.

One trial of each order, with individual spikes:

![Input spikes and memory activity for one trial of each order](figures/activity.png)

### What is remembered

The module stores one yes-or-no fact: whether group B has burst. It does not store which wires fired. Wires within a group spike at random during a burst, so no two bursts are alike, and only the joint activity of the group carries meaning.

### Learning

![Training loss for each gap](figures/learning.png)

## Conclusions

- A loop holds information for 32 times the time constant of its neurons, and beyond the gaps used in training.
- The loop is necessary: cutting it reduces accuracy to guessing at gaps of 20 and longer.
- The module stores only what this task requires: a single fact. It is not a general memory.
- The task does not force the network to hold its input. The answer to the first burst can be given at once, and the memory is needed only to ignore burst A when it comes second.
- Training a reusable memory calls for a task that asks for the stored content itself, after a delay of unpredictable length, and scores nothing before the request.

## Limits

- One seed per condition.
- Without the loop, the answer neurons were silent after training at gap 80. This shows that training failed there, not exactly how far such a network could reach.
