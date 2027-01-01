# 04 · Store and recall

Can a memory hold any pattern and give it back on request?

## Design

![One trial: a pattern, a wait of random length, a recall signal and the recalled pattern](../../docs/diagrams/store_recall_task.svg)

Four input groups form a pattern: each one either bursts or stays quiet, which gives 16 patterns. After a wait, a recall signal asks for the pattern, and each of four outputs must fire if its group was on.

```mermaid
flowchart LR
    I["4 groups<br/>and recall signal"] --> S["Store<br/>64 neurons"] --> R["Readout<br/>4 neurons"] --> O[Recalled pattern]
    S -->|loop| S
```

All neurons have a time constant of 5. The store and readout together form the memory block.

## What the task forces

| Rule | Consequence |
|---|---|
| Only steps after the recall signal are scored | The pattern cannot be answered early |
| The wait has a random length | The network must be ready at any moment |
| The output is the pattern itself | The content is stored, not a decision about it |
| Four patterns never appear in training | Success on them requires a general way to store |

## Controls

| Question | Control |
|---|---|
| Is the loop the memory? | Cut the loop after training |
| Does the recall signal matter? | Leave it out. Outputs before the signal are not scored, so the network may ignore it |
| Does the memory fade? | Test at a wait of 160, twice the longest in training |

After the recall signal, the inputs carry no information about the pattern, so blip counts cannot reveal it. Guessing recalls 6% of whole patterns and 50% of single groups.

## Run

From the repository root:

```bash
python experiments/04_store_recall/train.py --quick
python experiments/04_store_recall/train.py
python experiments/04_store_recall/evaluate.py
python experiments/04_store_recall/plot.py
```

`--quick` checks that learning starts and saves nothing.

## Results

![Recall against the length of the wait](figures/accuracy.png)

| Whole patterns recalled | Wait 5 | Wait 20 | Wait 80 | Wait 160, not trained |
|---|---|---|---|---|
| Patterns seen in training | 97.3% | 97.6% | 97.5% | 97.3% |
| New patterns | 46.7% | 8.4% | 0% | 0% |
| Loop cut | 9.1% | 9.1% | 9.1% | 9.1% |
| No recall signal | 97.9% | 97.6% | 97.3% | 97.2% |

### New patterns turn into familiar ones

![Each pattern beside what came back after 80 steps](figures/recall.png)

| Shown | Usually recalled after 80 steps |
|---|---|
| 0011 | 0111 |
| 0101 | 0100 |
| 1000 | 1001 or 0000 |
| 1110 | 1111 |

Each answer is a trained pattern that differs in one group, which is why single groups are still 75% correct. Recall of new patterns is partly correct after 5 steps and lost by 40: the input is taken in, and the loop then pulls it to the nearest state it knows.

### What the store keeps

![Activity of the store neurons late in the wait, by pattern](figures/memory.png)

Many neurons respond to combinations of groups. The store has not built one separate switch per group.

### Learning

![Loss as the waits grow longer](figures/learning.png)

## Conclusions

- A loop of fast neurons can hold 12 different patterns without fading, at twice the longest wait in training.
- The network memorized the patterns it was trained on. It did not learn a general way to store.
- It ignores the recall signal and shows the stored pattern continuously.

## Limits

- One seed.
