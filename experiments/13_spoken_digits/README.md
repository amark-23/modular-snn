# 13 · Spoken digits

How alike are two recordings of one word, before any learning?

## Data

The [Spiking Heidelberg Digits](https://doi.org/10.1109/TNNLS.2020.3044364) are spoken digits from zero to nine, in English and German, by 12 speakers. A model of the inner ear has turned them into spikes on 700 channels, which are in order of frequency. `datasets/spoken_digits.py` adds up every 10 neighbouring channels to 70 bands, in steps of 10 ms.

Two of the speakers occur only in the test part.

## Design

```mermaid
flowchart LR
    S[Sound: 70 bands] --> C[Cut into 8 time slices and 8 frequency ranges]
    C --> L{Louder than usual?}
    L --> D[64 digits]
```

An ear has to turn a sound into 64 digits. This experiment does it with a fixed rule, as a comparison for a trained ear. A sound is cut into 8 equal slices from beginning to end, and into 8 frequency ranges. A digit is on if its part of the sound holds a larger share of the spikes than in half of the training recordings.

The central system of [experiment 12](../12_plug_in/README.md) calls two codes different if at least 8 digits differ.

## What is measured

| Question | Measurement |
|---|---|
| How much do recordings of one word vary? | Differing digits for pairs by the same voice and by two voices |
| How far apart are different words? | The same for pairs of different words |
| Is the rule good enough for the central system? | Pairs judged correctly with the limit of 8 digits |
| Is any limit good enough? | The same with the limit that works best on the training part |

All pairs come from the test part.

## Run

From the repository root. The first line downloads 161 MB:

```bash
python -m datasets
python experiments/13_spoken_digits/evaluate.py
python experiments/13_spoken_digits/plot.py
```

## Figures

| File | Shows |
|---|---|
| `sounds.png` | Three words, each by three speakers |
| `distances.png` | Differing digits for the four kinds of pairs |

## Results

Digits that differ, of 64:

| Pair | Median | 90% of pairs |
|---|---|---|
| Same word, same voice | 16 | 9 to 27 |
| Same word, other voice | 24 | 14 to 35 |
| Other word, same voice | 31 | 18 to 43 |
| Other word, other voice | 33 | 21 to 44 |

Pairs of two voices that are judged correctly:

| Different from | Same word | Other word | Mean |
|---|---|---|---|
| 8 digits, the limit of the port | 0.2% | 100.0% | 50.1% |
| 29 digits, the best limit | 78.2% | 71.4% | 74.8% |

![Three words, each by three speakers](figures/sounds.png)

![Differing digits for the four kinds of pairs](figures/distances.png)

- With the limit of the port, nearly every recording counts as a new word.
- The code does carry information: the same word is closer than another word. The ranges overlap too much for any limit to separate them.
- A change of voice moves the code of a word by about 8 digits.
- Single spikes of background noise fill every recording from the first step to the last. The time slices therefore divide the recording and not the word.
- Speakers 4 and 5, who are not in the training part, make up 81% of the test part. Most pairs of two voices compare these two.
- 99% of the test recordings last at most one second.
