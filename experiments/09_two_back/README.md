# 09 · Two back

Can trained blocks be rewired for a new task without training them again?

## Task

Patterns keep arriving. Is each one different from the one **two patterns ago**?

| Arrives | One ago | Two ago | Answer |
|---|---|---|---|
| `1010` | – | – | quiet |
| `0110` | `1010` | – | quiet |
| `1010` | `0110` | `1010` | quiet |
| `0011` | `1010` | `0110` | fire |

## Design

![A turn-taker opens the gate to one of two copies of the trained blocks](../../docs/diagrams/two_back_network.svg)

The network of [experiment 08](../08_pattern_stream/README.md) compares each pattern with the last one it received. Two copies that receive the patterns in turn therefore compare each pattern with the one two patterns ago.

| Part | Origin |
|---|---|
| Switch | Experiment 07, frozen |
| Comparator | Experiment 08, frozen |
| Turn-taker | Trained here, on the signal alone |
| Collector | Set by hand |

The turn-taker is a recurrent block with one output per copy. A copy receives the input only while its output fires. It never sees the patterns, and it is not trained on the two-back task.

![When the turn may move, relative to the arrival of a pattern](../../docs/diagrams/turn_timing.svg)

The turn has to stay in place while a pattern arrives, which takes 5 steps, and has to have moved before the next one. After a missed or extra turn the copies swap places. They still alternate, so each copy soon compares with two patterns ago again, and only the answers around the slip are at risk.

Training begins with one signal and continues with more signals and longer gaps. The learning rate falls from stage to stage. In the later stages, half of the pauses have no background spikes at all, because a turn must also stay in place in complete silence.

## What is measured

| Question | Measurement |
|---|---|
| Does the rewired network solve the new task? | Patterns that are the same as, or different from, two ago |
| Is the new wiring needed? | The network of experiment 08 on the same task |
| Is the memory of the turn needed? | Cut the loop of the turn-taker |
| Do mistakes build up? | Accuracy at each position in streams of 12 |
| Does it hold for larger patterns and longer gaps? | 1, 4 and 8 groups, gaps of 20 to 160 steps |

Each copy receives every second pattern, so at a gap of 160 it holds a pattern for 320 steps.

## Run

From the repository root, after experiments 07 and 08:

```bash
python experiments/09_two_back/train.py --quick
python experiments/09_two_back/train.py
python experiments/09_two_back/evaluate.py
python experiments/09_two_back/plot.py
```

## Results

### The new task

![Share of correct answers by the gap between patterns, with both controls](figures/accuracy.png)

The score is the average of the accuracy on patterns that are the same as, and different from, two ago. At most one group changes.

| Correct answers | Gap 20 | Gap 40 | Gap 80 | Gap 160 |
|---|---|---|---|---|
| Taking turns, 1 group | 99.1% | 99.6% | 99.2% | 98.7% |
| Taking turns, 4 groups | 99.2% | 99.4% | 99.3% | 98.9% |
| Taking turns, 8 groups | 99.1% | 99.4% | 99.2% | 98.7% |
| Network of experiment 08, 4 groups | 49.6% | 50.1% | 50.6% | 49.6% |
| Loop of the turn-taker cut, 4 groups | 50.0% | 50.8% | 51.3% | 50.4% |

The network of experiment 08 compares with the previous pattern, which is usually different here. It therefore reports a difference almost every time: 94% of changed patterns are correct and 5% of repeated ones, at a gap of 20.

### One stream

![Turns, both memories and the answer while eight values arrive](figures/stream.png)

The turn moves 9 to 12 steps after each pattern arrives. Each memory changes only on its own turn. The third and fourth values differ from the ones just before them and match the ones two ago, and the output stays quiet.

### Slips along the stream

![Share of trials with the correct copy listening and with the correct answer, by position](figures/positions.png)

| Position | 1 | 3 | 6 | 9 | 12 |
|---|---|---|---|---|---|
| Correct copy listens | 99.8% | 97.5% | 96.6% | 94.2% | 93.6% |
| Correct answer, 4 groups | 100.0% | 98.3% | 99.4% | 99.6% | 99.4% |

Slips build up, and wrong answers do not. After a slip the two copies have swapped places, and the comparison is still with two patterns ago once both have received a new pattern.

### Learning

![Loss of the turn-taker by training stage](figures/learning.png)

Alternating was learned in the first three stages, within 600 updates. In the last two stages the loss did not fall further, and it rose a little in the sixth. The best weights of every stage were kept.

The later stages matter for long gaps. Trained with a constant learning rate, without silent pauses and with gaps up to 80, the turn-taker became unstable in its last stage:

| 4 groups | First training | This training |
|---|---|---|
| Correct answers at gap 160 | 97.5% | 98.9% |
| Correct copy listens at position 12, gap 20 | 94.8% | 93.6% |

## Conclusions

- Blocks trained to compare with the previous pattern solve the two-back task after rewiring, with their weights unchanged.
- The same blocks with the old wiring are at chance, so the new wiring makes the difference.
- One spiking block can route the input of others. It was trained on the signal alone.

## Limits

- One seed.
- The turn-taker was trained, so the full network is not free of training. The blocks that handle patterns are.
- The turn still slips in about 0.5% of patterns at a gap of 20.
