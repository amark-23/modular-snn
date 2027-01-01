# 14 · Real ear

Can an ear learn one code per word, whoever speaks?

## Design

![Bands of sound go to three groups of listeners, by pitch. Their spikes add up to 64 sums, whose signs are the digits](../../docs/diagrams/ear.svg)

- **Listeners.** Recurrent neurons, whose loops carry what was heard so far. Half of them forget within about 50 ms and half within about 200 ms.
- **Strength.** Each group scales its inputs by one fixed number. High pitch has few spikes, and without this the other groups would drown it out.
- **Code layer.** One slowly leaking sum per digit. The sums never spike. At the end of the sound, a sum above zero is a digit that is on.

The code is read at a fixed step, 1.2 seconds after the start. The ear does not send it to a port yet.

### Learning

![Codes of the same word are pulled together until at most 4 digits differ. Codes of other words are pushed apart until at least 16 differ](../../docs/diagrams/code_learning.svg)

The ear is never told which word it hears, only whether two recordings are of the same word. The central system calls two codes different from 8 digits on, and both goals leave room around this limit.

A digit that is always on, or always off, says nothing about the word. The ear is therefore also asked to have every digit on about half of the time.

The final weights are kept, and not those with the best score along the way. The score on two voices is too uncertain to choose by.

### Voice changes

Another voice is higher or lower, and slower or faster. In training, every recording is therefore shifted by up to 5 bands and played up to 20% slower or faster, each time by another random amount.

## What is compared

| Version | Question |
|---|---|
| Three pitch groups, 3 × 64 neurons | |
| One group, 192 neurons | Does the split by pitch help? |
| Three pitch groups without voice changes | Do the changed recordings help? |
| Fixed rule of [experiment 13](../13_spoken_digits/README.md) | Does learning help? |

One group has as many neurons as three groups, and three times as many connections in its loops.

## Voices

| Voices | Used for |
|---|---|
| 8 voices | Training |
| 3 and 9 | Following the progress of training |
| 4 and 5 | The result. No ear has heard them |

All scores are for pairs of recordings by two different voices. The mean gives same words and other words equal weight, so an ear that gives every word one code, or every recording its own, scores 50%.

Scores are given for the limit of the port, and for the limit that gives the highest mean on the same pairs. The second shows how separate the codes are, wherever the limit should be. A digit counts as idle if it has the same value in more than 97% of the recordings.

## Run

From the repository root, after the download in experiment 13:

```bash
python experiments/14_real_ear/train.py --quick
python experiments/14_real_ear/train.py
python experiments/14_real_ear/evaluate.py
python experiments/14_real_ear/plot.py
```

The quick check prints how long the full training takes.

## Results

Pairs of the two voices that no ear has heard:

| Version | Same word, limit 8 | Other word, limit 8 | Mean, limit 8 | Mean, ideal limit | Ideal limit |
|---|---|---|---|---|---|
| Fixed rule | 0.0% | 100.0% | 50.0% | 78.0% | 29 |
| Three pitch groups | 60.9% | 99.0% | 79.9% | **91.2%** | 17 |
| One group | 61.0% | 98.4% | 79.7% | 87.7% | 16 |
| Three pitch groups, no voice changes | 51.4% | 99.1% | 75.3% | 88.2% | 19 |

Recordings of voices from the training, which were not used in training themselves:

| Version | Mean, limit 8 | Mean, ideal limit | Ideal limit |
|---|---|---|---|
| Three pitch groups | 90.2% | 95.1% | 13 |
| One group | 98.0% | 98.9% | 10 |
| Three pitch groups, no voice changes | 93.3% | 97.1% | 15 |

![Differing digits for same and other words, for every version](figures/distances.png)

- **Learning helps.** Two voices that say the same word differ in 6 digits at the median, and in 23 with the fixed rule.
- **The split by pitch helps with new voices.** One group is better with the voices it knows and worse with new ones, so it has learned more about the voices themselves.
- **Voice changes help in the same way.** Without them, known voices score higher and new voices lower.
- **The limit of 8 is too strict.** Codes of other words differ in 33 digits at the median, which leaves room for a higher limit. At 16, three pitch groups recognise 89.7% of the same words and tell 92.6% of the other words apart.

Every version was trained once, and there are only two new voices. Differences of a few percent between the versions are therefore uncertain.

### The codes

![Codes of three pitch groups, one row per recording](figures/codes.png)

Every word has its own pattern, and no digit is idle. "Acht", "eight" and "seven" are nearly the same every time, while "sieben", "two" and "zero" vary the most.

![Mean differing digits between every two words](figures/words.png)

The closest words are "nine" and "neun" with 9 digits, and "one" with either of them with 11. They also sound the most alike.
