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

## Figures

| File | Shows |
|---|---|
| `speed.png` | How soon each switch shows a value |
| `stream.png` | Outputs and store neurons during a stream |
| `accuracy.png` | Correct steps by the gap between values |
| `learning.png` | Loss as the gaps grow longer |
