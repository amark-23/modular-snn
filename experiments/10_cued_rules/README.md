# 10 · Cued rules

Can a cue switch one network between two tasks?

## Task

Patterns keep arriving, and now and then a brief cue names the rule for the patterns that follow:

| Cue | Question about each pattern |
|---|---|
| One back | Is it different from the previous pattern? |
| Two back | Is it different from the pattern before the previous one? |

## Design

![A trained unit stores the cue and detects when it changes. Both control a trained turn-taker, which opens the gate to one of two copies of the pattern blocks](../../docs/diagrams/cued_rules_network.svg)

Nothing is trained in this experiment. Every block comes from an earlier one and is frozen:

| Part | Origin | Role there | Role here |
|---|---|---|---|
| Switch and comparator, two copies per group | 07, 08 | Compare patterns | Compare patterns |
| Switch and comparator, one more copy | 07, 08 | Hold a digit, and detect a different one | Hold the rule, and detect a change of rule |
| Turn-taker | 09 | Pass the turn at every signal | Pass the turn at every signal it hears |
| Collector | Set by hand | | |

The turn-taker itself knows no rules. The wiring decides what it hears:

- The signal of a pattern reaches it only while the stored rule is two back.
- A change of rule reaches it as one more signal.

The comparator spikes for about 9 steps, and a signal lasts 5 steps on 8 wires. `calibrate.py` therefore tests how many wires a change of rule should drive, and keeps the number that is most reliable for every kind of event.

![Where each pattern goes under the two rules](../../docs/diagrams/cued_turns.svg)

Under the one-back rule every pattern goes to the same copy. Under the two-back rule the copies alternate. When the rule changes, the cue itself moves the turn:

| Change | The turn moves to | Reason |
|---|---|---|
| Two back → one back | The copy that holds the last pattern | The next pattern is compared with it |
| One back → two back | The other copy | The last pattern must survive the next one |

The first pattern after a change to two back has no valid answer and is not scored. The pattern it should be compared with was overwritten, because one back needs only the last one.

## What is measured

| Question | Measurement |
|---|---|
| Can one network follow both rules? | Accuracy under each rule, in streams where the rule changes three times |
| Does it need the cue? | The network of experiment 08, which cannot receive one |
| Is the stored rule needed? | Cut the loop of the switch that holds it |
| How quickly does it adapt? | Accuracy by position after a change |
| Does it hold for larger patterns? | 1, 4 and 8 groups |

A rule has to be held for up to 400 steps, at a gap of 80.

## Run

From the repository root, after experiments 07, 08 and 09:

```bash
python experiments/10_cued_rules/calibrate.py
python experiments/10_cued_rules/evaluate.py
python experiments/10_cued_rules/plot.py
```

## Results

### How strongly a change of rule must act

![Share of events after which the turn is right, by number of wires](figures/calibration.png)

| Events handled correctly | 1 wire | 2 wires | 3 wires, chosen | 4 wires | 8 wires |
|---|---|---|---|---|---|
| Cue changes the rule: move | 28.6% | 95.5% | 96.7% | 90.2% | 33.3% |
| Cue repeats the rule: stay | 99.8% | 99.6% | 99.3% | 99.2% | 97.3% |
| Pattern under two back: move | 99.2% | 99.1% | 98.8% | 98.1% | 96.3% |
| Pattern under one back: stay | 99.8% | 99.8% | 99.8% | 99.6% | 99.3% |

One wire is too weak to move the turn, and five or more are too strong. Two and three both work.

### Two rules in one network

![Share of correct answers under each rule, by gap](figures/accuracy.png)

The score is the average of the accuracy on patterns that are the same and different under the current rule.

| Correct answers, 4 groups | One back, gap 25 | Gap 40 | Gap 80 | Two back, gap 25 | Gap 40 | Gap 80 |
|---|---|---|---|---|---|---|
| With cues | 99.2% | 99.2% | 98.8% | 98.4% | 98.9% | 98.0% |
| Network of experiment 08 | 99.8% | 99.7% | 99.7% | 54.3% | 55.2% | 55.6% |
| Memory of the rule cut | 99.8% | 99.8% | 99.7% | 54.3% | 55.2% | 55.6% |

With 1 and 8 groups the scores are within one percentage point of these. Without the stored rule, the network stays with one back whatever the cue says.

### One stream

![Rule, change of rule, turns, both memories and the answer while the rule changes twice](figures/stream.png)

Each cue that changes the rule produces one burst of "changed" and moves the turn once. Under two back the turn alternates, and under one back it stays.

### After a change of rule

![Accuracy by position after the rule changes](figures/after_change.png)

| Pattern after the change, 4 groups, gap 40 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Now one back | 98.0% | 99.5% | 99.5% | 99.3% |
| Now two back | not scored | 98.5% | 99.3% | 98.7% |

The network follows a new rule at once.

### Silence has to be trained

Under one back the turn-taker hears nothing at all. An earlier version of it, trained only with background noise on its wires, did not always stay in place:

| 4 groups, gap 40 | Without silence in training | With silence in training |
|---|---|---|
| Turn stays at a pattern under one back | 96.4% | 99.8% |
| Second pattern after a change to one back | 91.7% | 99.5% |
| All patterns under one back | 97.2% | 99.2% |
| All patterns under two back | 99.4% | 98.9% |

The first row comes from the calibration, with gaps of 25 to 60. The two trainings also differ in learning rate and in the longest gap, so silence is the likely cause of the difference and not a proven one.

## Conclusions

- A brief cue switches one network between two tasks, in the middle of a stream.
- No block was trained on this task. A switch trained on digits holds a rule, and a comparator trained on digits detects a change of rule.
- A single turn-taker trained from scratch to follow both rules did not get beyond 84% on streams of four events. Joining trained blocks did better than training one block for everything.
- Blocks trained apart have to be matched when they are joined. Here one number had to be tuned, and a wrong value made the network fail. A block also has to be trained for the input that it will meet after joining, silence included.

## Limits

- One seed for every block.
- The turn-taker is the least reliable block. A cue that changes the rule fails to move the turn correctly in about 3% of cases.
- The attempt to train a single turn-taker was a short run of 1600 updates, so it does not show that such training is impossible.
- The gates and the collector are set by hand.
- The silent pauses were added to the training of the turn-taker because this experiment needed them.
