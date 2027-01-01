# 05 · Switch bank

Can copies of one small trained block replace a larger block, without further training?

## Design

![One trained switch is copied once per input group, and the answers are joined into a pattern](../../docs/diagrams/switch_bank.svg)

A switch is a memory block that holds one on or off: 16 store neurons with a loop, and one readout neuron. One switch is trained on the task of [experiment 04](../04_store_recall/README.md) with a single group. It is then frozen and copied once per group. The copies have no connections to each other.

| | Experiment 04 | This experiment |
|---|---|---|
| Memory for 4 groups | One block of 64 neurons | 4 switches of 16 neurons |
| Trained on | 12 of the 16 patterns | On and off, one group |
| Tested on | All 16 patterns | All 16 patterns |

Banks of 8 and 32 switches use the same trained switch. They are tested on all 256 patterns of 8 groups and on 10,000 random patterns of 32 groups.

## What is measured

| Question | Measurement |
|---|---|
| Do copies handle patterns that one block could not? | Recall of 4 groups beside the results of experiment 04 |
| How reliable is a switch? | Recall by 1, 4, 8 and 32 copies |
| Do copies disturb each other? | Measured recall against the value expected from independent mistakes |
| Is the loop the memory? | Cut the loops after training |

Copies cannot mix groups, because nothing connects them. The open questions are how reliable one switch becomes and how far its mistakes add up.

## Run

From the repository root:

```bash
python experiments/05_switch_bank/train.py --quick
python experiments/05_switch_bank/train.py
python experiments/05_switch_bank/evaluate.py
python experiments/05_switch_bank/plot.py
```

## Results

### Switches against one block

![Recall of 4 groups by switches and by the single block of experiment 04](figures/comparison.png)

| Whole patterns recalled, 4 groups | Wait 5 | Wait 80 | Wait 160, not trained |
|---|---|---|---|
| 4 switches, any pattern | 99.4% | 99.2% | 99.1% |
| One block, trained patterns | 97.3% | 97.5% | 97.3% |
| One block, new patterns | 46.7% | 0% | 0% |
| 4 switches, loops cut | 6.5% | 5.6% | 6.8% |

Both use 64 store neurons. The switch has 545 trained values, which all copies share. The single block has 6980.

### Growing the bank

![Recall by banks of 1 to 32 switches](figures/scaling.png)

| Switches | 1 | 4 | 8 | 32 |
|---|---|---|---|---|
| Whole patterns recalled, wait 80 | 99.8% | 99.2% | 98.6% | 93.7% |
| Expected from independent mistakes | | 99.2% | 98.4% | 93.8% |

The copies do not disturb each other: recall falls only because there are more switches that can make a mistake.

### How a switch holds its value

![Store neurons of one switch while it holds off and on](figures/switch.png)

Two groups of neurons take turns. One fires while the switch is off, and the other while it is on. Holding off is therefore an active state as well, like the two sides of a flip-flop. An input moves the switch from one state to the other within a few steps.

Accuracy is nearly the same after 5 and after 160 steps, so most mistakes happen when the input is read and not during the wait.

### Learning

![Loss as the waits grow longer](figures/learning.png)

## Conclusions

- Copies of one small trained block store patterns that no part of the system was trained on.
- They do so more accurately than a single block of the same size on its own training patterns.
- A bank can grow without training, at the cost of accuracy: one switch is right in 99.8% of trials, and every copy adds its own mistakes.

## Limits

- One seed.
- Copies cannot mix groups by construction. The comparison shows the benefit of that structure, not a learned skill.
- A switch can be turned on but has no input that turns it off again.
