# 02 · Spike order

How long a gap can a module bridge with its leak alone?

## Design

![Two trials with opposite burst orders feed one module with two output neurons](../../docs/diagrams/spike_order_task.svg)

Channel groups A and B each produce one burst. The module must report which came first. Both orders contain the same number of spikes on average, so the answer is only in the timing.

```mermaid
flowchart LR
    L["Lead-in<br/>400 steps of background"] --> O["Onset window<br/>first burst starts at random"] --> G["Gap<br/>5, 20 or 80 steps"] --> B[Second burst]
    O -.-> S[Scored period]
    G -.-> S
    B -.-> S
```

| Setting | Value |
|---|---|
| Time constants | 5, 20, 80 |
| Gaps | 5, 20, 80 |
| Model | One `FeedforwardModule`: 32 inputs, 2 LIF neurons |
| Training | 1000 updates of 64 trials |
| Test | 2000 new trials |
| Seeds | 1 per condition |

## Controls

| Shortcut | Control | Outcome |
|---|---|---|
| Spike counts differ between orders | Linear classifier on counts alone (`check.py`) | 49 to 50%: no information |
| Membrane settling reveals the time since the trial began | 400-step lead-in, then a test with 800 steps | Accuracy holds, within 0.3 points or better |

The lead-in is essential. Without it, a module with time constant 5 reached 69% at gap 80, although its membrane keeps almost nothing for that long. It was using the trial start as a clock: accuracy was 95% for the earliest bursts and 52% for the latest.

## Run

```bash
python experiments/02_spike_order/check.py
python experiments/02_spike_order/run.py     # about 8 minutes on 2 CPU cores
python experiments/02_spike_order/plot.py
```

## Results

![Accuracy against gap for each time constant](figures/accuracy.png)

| Time constant | Gap 5 | Gap 20 | Gap 80 |
|---|---|---|---|
| 5 | 99.0% | 58.3% | 52.5% |
| 20 | 99.6% | 94.7% | 68.4% |
| 80 | 98.8% | 97.8% | 93.9% |

Accuracy is high while the gap is no longer than the time constant. At a gap of four time constants, where 2% of the first burst remains, it falls to 58% and 68%.

With time constant 5 and gap 80, the module stays silent and always gives the same answer. The 52.5% is the share of that answer in the test set.

### How the module solves it

![Input spikes and membrane potentials for one trial of each order](figures/trials.png)

Time constant 20, gap 20. Each neuron is excited by its own group and strongly inhibited by the other. The first burst makes its neuron spike and pushes the other far below the threshold. When the second burst arrives, that neuron is still too inhibited to respond. The memory is the inhibition, and it lasts as long as the leak allows.

### Learning

![Training loss for each condition](figures/learning.png)

## Training settings that mattered

- **Scored period.** Counting spikes during the lead-in drove six of nine modules to silence, which stops learning. Only the period after the lead-in is scored.
- **Surrogate slope.** With slope 25, modules with time constant 80 still fell silent. Slope 5 gives neurons far from the threshold a usable gradient.

## Limits

- One seed per condition, so the spread between training runs is unknown.
- Trials end 5 steps after the latest possible second burst. Responses to that burst can be cut short, which may reveal the order without memory and raise scores at long gaps. [Experiment 03](../03_recurrent_memory/README.md) uses a 100-step tail instead.

## Conclusions

- A module without recurrence needs a time constant at least as long as the delay it must bridge.
- Longer delays need slower neurons or recurrent connections.
