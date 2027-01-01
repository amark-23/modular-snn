# 11 · Hold and recall

Can a cue protect a memory from new patterns, and read it out?

## Task

Brief cues give one of three instructions:

| Instruction | Patterns that follow | Kept pattern |
|---|---|---|
| Store | Compared with the previous one | Replaced by each pattern |
| Hold | Compared with the kept one | Protected |
| Recall | None arrive | Shown at the output |

```mermaid
flowchart LR
    S([store]) --> A[1010] --> B[0110] --> H([hold]) --> C[0111] --> D[0110] --> R([recall]) --> O[/0110/]
    B -.- b(different)
    C -.- c(different from 0110)
    D -.- d(same as 0110)
```

## Design

![Two switches keep the instruction. One controls the gate into the pattern memory and the other the gate out of it](../../docs/diagrams/hold_recall_network.svg)

Nothing is trained in this experiment:

| Part | Origin |
|---|---|
| Two switches for the instruction | Experiment 07, frozen |
| One switch and one comparator per group | Experiments 07 and 08, frozen |
| Gates and collector | Set by hand |

The instruction consists of two bits, each kept by a switch. Hold closes the gate into the memory. Recall opens the gate out of it, and leaves hold on. The comparator always receives the patterns, so a pattern can be compared without being stored.

In its training, the comparator saw the memory change after every different pattern. During a hold the memory stays the same, which is new to it.

## What is measured

| Question | Measurement |
|---|---|
| Does each instruction work? | Accuracy under store and hold, and whole patterns recalled correctly |
| Does one kept pattern survive several comparisons? | Accuracy at each of the four patterns of a hold |
| Is the gate into the memory needed? | The same network with the gate always open |
| Does anything leave the memory without a request? | Trials with any recall output outside a recall |
| Does it hold for larger patterns? | 1, 4 and 8 groups |

Each stream stores four patterns, holds the last one through four more, recalls it, and then does all of this again. The first pattern stored after a hold is not scored, because the pattern before it was not kept.

A recalled digit counts as correct only if its "on" and "off" outputs are both right 24 steps after the cue.

## Run

From the repository root, after experiments 07 and 08:

```bash
python experiments/11_hold_recall/evaluate.py
python experiments/11_hold_recall/plot.py
```

## Results

### Each instruction

![Accuracy for store, hold and recall by the gap between patterns](figures/accuracy.png)

| Correct, gap 40 | Store | Hold | Recall, whole pattern |
|---|---|---|---|
| 1 group | 99.4% | 96.3% | 99.0% |
| 4 groups | 99.7% | 98.3% | 98.3% |
| 8 groups | 99.6% | 99.0% | 98.0% |
| 4 groups, hold ignored | 99.8% | 76.0% | 50.0% |

With hold ignored, recall returns the last pattern that arrived. That pattern equals the kept one in about half of the trials.

Something left the memory without a request in 0.3% to 1.9% of the trials, each with 22 events.

### One kept pattern, several comparisons

![Accuracy at each pattern of a hold](figures/hold.png)

| Pattern during the hold, 4 groups, gap 40 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Gate closed by hold | 99.1% | 98.2% | 98.4% | 97.7% |
| Hold ignored | 99.4% | 68.1% | 68.5% | 67.7% |

The comparator copes with a memory that does not change after a different pattern, although it was not trained for that. It loses about one percentage point.

### One stream

![Gates, memory, answers and recalled patterns in one stream](figures/stream.png)

The memory keeps 0110 while four patterns arrive, and the recall cue brings 0110 to the output.

## Conclusions

- Two switches and two gates are enough to protect a memory and to read it on request, with no training.
- The same switch now serves as pattern memory, as rule memory and as both bits of an instruction.

## Limits

- One seed for every block.
- The gates and the collector are set by hand.
- The behaviour is that of a register with a comparator. Registers and logic gates could do the same without errors.
