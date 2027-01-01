# 06 · Same or different

Can trained blocks of different kinds be combined to answer a question that none of them was trained on?

## Design

Two patterns arrive with a wait in between. The network must fire if they differ and stay quiet if they are the same.

![A frozen switch and a comparator per input group, and one collector for all groups](../../docs/diagrams/same_different_network.svg)

| Block | Origin | Trained values |
|---|---|---|
| Switch | [Experiment 05](../05_switch_bank/README.md), frozen | 545 |
| Comparator | Trained here, on one group | 305 |
| Collector | Set by hand: one neuron that fires if any comparator does | 0 |
| Routing | Set by hand: pattern 1 goes only to the switches, pattern 2 only to the comparators | 0 |

A switch and a comparator form a `MatchUnit`. One unit is trained on a single group, then copied once per group.

### The comparator

![Switch output, second pattern and compare signal lead to 16 hidden neurons and one output neuron](../../docs/diagrams/comparator.svg)

| Switch holds | Arrives now | Comparator |
|---|---|---|
| off | off | quiet |
| on | on | quiet |
| on | off | fires |
| off | on | fires |

This is the XOR function, which needs a hidden layer. The compare signal is necessary for the third case, in which nothing arrives.

## What is measured

| Question | Measurement |
|---|---|
| Does the combination work on whole patterns? | 4 and 8 groups, with no training beyond one group |
| Does it notice small changes? | Trials in which exactly one group changes |
| Does the answer depend on the memory? | Cut the loops of the switches |
| What does the modular structure add? | An ordinary recurrent network with as many neurons, trained on the whole task with four patterns held out |

Half of the trials contain equal patterns, so guessing gives 50%. In the comparison, both networks see the same kinds of trials.

## Run

From the repository root, after experiment 05:

```bash
python experiments/06_same_different/train.py --quick
python experiments/06_same_different/train.py
python experiments/06_same_different/evaluate.py
python experiments/06_same_different/plot.py
```

`--network modular` or `--network ordinary` trains only one of the two.

## Results

### Modular against ordinary

![Correct answers by wait for both networks on 4 groups](figures/comparison.png)

Four groups, with at most one changed. Guessing gives 50%.

| Correct answers | Wait 5 | Wait 20 | Wait 80 | Wait 160 |
|---|---|---|---|---|
| Modular, new patterns | 46.5% | 99.4% | 99.5% | 99.3% |
| Ordinary, trained patterns | 81.5% | 83.1% | 83.3% | 83.8% |
| Ordinary, new patterns | 51.8% | 54.1% | 54.3% | 54.6% |
| Modular, loops cut | 50.3% | 49.7% | 49.7% | 49.5% |

"New" refers to the four patterns held out from the ordinary network. Every whole pattern is new to the modular network, which was trained on single groups.

| | Modular | Ordinary |
|---|---|---|
| Neurons for 4 groups | 137 | 136 |
| Trained values | 850 | 23,896 |

### More groups

![Correct answers for 1, 4 and 8 groups by type of trial](figures/scaling.png)

| Wait 80 | 1 group | 4 groups | 8 groups |
|---|---|---|---|
| Same pattern | 99.6% | 99.2% | 97.6% |
| One group changed | 99.8% | 99.7% | 99.7% |
| Any number changed | | 99.9% | 100.0% |

False alarms grow with the number of groups, because one wrong comparator is enough to trigger the collector.

### How the comparator works

![Switch output, hidden neurons and answer in the four cases](figures/comparator.png)

The answer neuron fires only in the two cases that differ. The switch has the same output in the second and third case, so the difference must come from the second pattern. Some hidden neurons fire for a particular combination, others for the signal in every case, and a few stay silent throughout.

### The switch needs time

At a wait of 5 steps the modular network fails: it answers "different" to nearly everything. The output of the switch starts about 10 steps after the input. Nothing in experiment 05 rewarded a faster output, because the answer could come at any time in the 30 steps after the recall signal.

For the same reason the comparator is trained on waits of 15 to 30 steps. Training on waits from 5 steps included trials that it could not solve, and accuracy stopped at 96.6%.

### Learning

![Loss of the comparator and of the ordinary network](figures/learning.png)

## Conclusions

- Two blocks trained separately, each on a single group, answer a question about whole patterns that neither was trained on.
- The answer depends on the memory: without the loops, accuracy is at guessing.
- An ordinary network with as many neurons did worse on patterns it was trained on, and was near guessing on new ones.
- Connecting blocks exposes requirements that were invisible before. A switch that passed its own test was too slow for the block after it.

## Limits

- One seed for each network.
- The ordinary network did not reach its training target and its loss was unstable. Longer training or other settings could improve it, so the gap on trained patterns may shrink.
- Routing and collector are set by hand. The structure also contains the knowledge that groups are compared one by one, which the ordinary network has to discover.
