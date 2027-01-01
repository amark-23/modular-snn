# 07 · Fast switch

Can a switch show its value promptly, say when it has none, and be rewritten?

## Why

In [experiment 06](../06_same_different/README.md) the switch of experiment 05 held its value but showed it about 10 steps late. Its silence could mean "off" or "not ready". It also had no way to return to off.

## Design

![A stream of values with the two outputs that the switch must show](../../docs/diagrams/fast_switch_task.svg)

| | Switch of experiment 05 | New switch |
|---|---|---|
| Outputs | One: fires for on | Two: one fires for on, the other for off |
| Silence means | Off, or not ready | No value yet |
| Scored | Total spikes in 30 steps | Every step, from 10 steps after a value arrives |
| Writing | Turns on, never off | A store signal takes over the current input, on or off |
| Store neurons | 16 | 32 |

Training uses streams of 3 values. Tests use streams of 8 values, and gaps of up to twice the longest in training.

An output counts as on at a step if it spiked at least twice in the last 5 steps.

## What is measured

| Question | Measurement |
|---|---|
| How soon can a value be read? | Share of correct trials by steps since the value arrived, beside the old switch |
| Can it be rewritten? | Values that change, and values that repeat |
| Does it last? | Gaps of 12 to 160 steps in streams of 8 values |
| Is the loop the memory? | Cut the loop after training |

## Run

From the repository root, after experiment 05:

```bash
python experiments/07_fast_switch/train.py --quick
python experiments/07_fast_switch/train.py
python experiments/07_fast_switch/evaluate.py
python experiments/07_fast_switch/plot.py
```

## Results

### Speed

![Share of trials with the value shown, by steps since it arrived](figures/speed.png)

| Trials with the value shown | Step 8 | Step 10 | Step 12 | Step 20 | Step 29 |
|---|---|---|---|---|---|
| New switch, first value | 79.9% | 100.0% | 100.0% | 100.0% | 100.0% |
| New switch, value changes | 60.1% | 97.7% | 99.6% | 99.5% | 99.5% |
| Switch of experiment 05, "on" | 0.6% | 0.7% | 1.0% | 52.5% | 98.7% |

The new switch can be read about 12 steps earlier. The input itself lasts 5 steps, and the reading needs 2 spikes within 5 steps, so little of the remaining delay can be saved.

### Following a stream

![Outputs and store neurons while the values on, off, off, on, on, off arrive](figures/stream.png)

The two outputs take turns, and both are quiet before the first value. Inside the store, three patterns of activity correspond to no value, on and off. When a value repeats, the store reacts briefly and the outputs stay as they are.

### Duration

![Share of steps with the correct value, by the gap between values](figures/accuracy.png)

| Steps with the correct value | Gap 12 | Gap 20 | Gap 40 | Gap 80 | Gap 160, not trained |
|---|---|---|---|---|---|
| New switch | 99.6% | 99.7% | 99.7% | 99.7% | 99.6% |
| Loop cut | 60.5% | 30.8% | 13.9% | 6.6% | 3.2% |

With the loop cut, the outputs still respond to each value and then fall silent, so long gaps give the lowest scores.

### Learning

![Loss as the gaps grow longer](figures/learning.png)

Training took 800 updates. The switch of experiment 05 took 3700.

## Conclusions

- Delay and ambiguity in the old switch came from what it was trained for. Scoring every step removed both.
- One loop of fast neurons keeps three states apart, moves between them on a signal, and holds each of them for at least 160 steps.
- Scoring every step also gives the network more feedback per trial, which may explain the shorter training.

## Limits

- One seed.
- A value that changes is wrong in about 0.5% of trials, and such an error lasts until the next value.
