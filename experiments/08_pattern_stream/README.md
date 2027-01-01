# 08 · Pattern stream

Can the combined blocks compare every pattern in a stream with the one before, without routing set by hand?

## Design

![A frozen fast switch and a comparator read the same wires, with one copy per group and one collector](../../docs/diagrams/pattern_stream_network.svg)

| | [Experiment 06](../06_same_different/README.md) | This experiment |
|---|---|---|
| Input | Two patterns | A stream of patterns |
| Switch | Experiment 05 | [Experiment 07](../07_fast_switch/README.md), frozen |
| Routing | Set by hand: one pattern to each block | None: both blocks receive every pattern |
| Hidden layer of the comparator | No loop | Loop |
| Collector | Set by hand | Set by hand |

The switch is rewritten by the same pattern that the comparator has to judge. Its old value remains visible for only 2 to 5 steps, while the input lasts 5 steps. The comparator therefore has to catch the old value in time. Its loop can keep that value for a moment.

The collector returns to zero after every spike. Otherwise input from several groups would pile up and keep it firing into the next pattern. Its spikes come one step after those of the comparators, so its answer is read one step later.

Only the comparator is trained, on streams of a single group. The unit is then copied once per group.

## Task

```mermaid
flowchart LR
    A[1010] --> B[1010] --> C[1000] --> D[0110]
    A -.- a(quiet: nothing before)
    B -.- b(quiet: same)
    C -.- c(fire: different)
    D -.- d(fire: different)
```

Each pattern after the first is a repetition or a change, with equal chances. The answer is the number of spikes within 12 steps of its arrival: more than 2 means different.

## What is measured

| Question | Measurement |
|---|---|
| Can it compare and store in the right order? | Repeated and changed patterns, in streams of 8 |
| Does it stay quiet when there is nothing to compare? | First pattern of each stream |
| How closely can patterns follow each other? | Gaps of 12 to 160 steps |
| Does it work on whole patterns? | 4 and 8 groups, with no training beyond one group |
| Does the reset of the collector matter? | Full reset against a reset by one threshold, 8 groups |
| Does the answer depend on the memory? | Cut the loops of the switches |

## Run

From the repository root, after experiment 07:

```bash
python experiments/08_pattern_stream/train.py --quick
python experiments/08_pattern_stream/train.py
python experiments/08_pattern_stream/evaluate.py
python experiments/08_pattern_stream/plot.py
```

## Results

### Comparing in a stream

![Switch, hidden neurons and output of one unit while it follows six values](figures/stream.png)

The output begins to fire about 3 steps after a changed value arrives and stops about 9 steps later. It stays quiet for the first value and for repetitions. By then the switch has nearly dropped an old "off" and is letting go of an old "on", so the comparison takes place in the first few steps.

### Accuracy by gap

![Share of correct answers by the gap between patterns](figures/accuracy.png)

The score is the average of the accuracy on repeated and on changed patterns. At most one group changes.

| Correct answers | Gap 12 | Gap 20 | Gap 40 | Gap 80, not trained | Gap 160, not trained |
|---|---|---|---|---|---|
| 1 group | 99.3% | 99.8% | 99.7% | 99.6% | 99.5% |
| 4 groups | 99.5% | 99.8% | 99.8% | 99.7% | 99.4% |
| 8 groups | 99.6% | 99.8% | 99.8% | 99.6% | 99.5% |
| 4 groups, loops of the switches cut | 52.1% | 50.0% | 50.0% | 50.0% | 50.0% |

Without the memory, the network reports no change at all from gap 20 onwards.

### Whole patterns

![Share of correct answers by type of pattern for 1, 4 and 8 groups](figures/scaling.png)

The unit was trained on one group only. Its copies keep the accuracy for 4 and 8 groups at a gap of 20.

### Reset of the collector

![Repeated patterns judged correctly with a full and a partial reset of the collector](figures/collector.png)

The hardest case is a repeated pattern that follows closely after several groups changed together:

| Repeated patterns judged correctly, 8 groups, any number change | Gap 12 | Gap 20 | Gap 40 | Gap 80 | Gap 160 |
|---|---|---|---|---|---|
| Full reset | 96.6% | 99.3% | 99.5% | 99.2% | 99.0% |
| Reset by one threshold | 64.8% | 99.3% | 99.5% | 99.2% | 99.0% |

With the partial reset, the collector continues to fire after the units have stopped, and those spikes count towards the next pattern. The full reset prevents this.

The remaining errors at gap 12 fit the comparators' own late spikes. A single unit still fires at step 11 in about 80% of trials, and at step 12 in about 30%. With more groups changing at once, it is more likely that at least one is late.

### Learning

![Loss of the comparator during training](figures/learning.png)

Most of the learning took about 150 updates. Training stopped at 2800, when the accuracy reached the target.

## Conclusions

- A switch and a comparator that read the same wires can compare and then store, in that order, without routing set by hand.
- A unit trained on one group works for 8 groups with no further training.
- Parts that work one at a time can still interfere when combined. Here the sum of several correct answers overloaded the collector, and its reset rule decided the accuracy at short gaps.

## Limits

- One seed.
- The comparator has a loop and the version without one was not tested, so this experiment does not show that the loop is needed.
- The collector is set by hand.
- With 8 groups, about 3% of repeated patterns are still misjudged at gap 12.
