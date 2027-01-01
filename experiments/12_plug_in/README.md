# 12 · Plug in

Can a module plug into the central system, be swapped and be removed, without any change to the rest?

## Design

![A fake ear plugs into one of two ports. Behind the ports are the gates, the memory, the comparators and a counter, and an output port](../../docs/diagrams/plug_in.svg)

The modules agree only on the port. Its lines carry spikes:

| Lines | Meaning |
|---|---|
| On and off, one of each per digit | Both silent means that the sender does not know this digit |
| Ready | The digits are to be read at this step |
| Last | The final item of a sequence. Not used yet |
| Details | Free for information beyond the digits. Not used yet |

An item is sent once, as a burst of 5 steps. The output port has the same format as the input ports.

The ear in this experiment is a stand-in. Every word has a fixed random code of 64 digits, and nothing is heard or learned. This tests the port and the central system before a real ear exists.

Two parts of the central system are new, and both are set by hand:

- **Reader.** One line of the port spikes at every step of a burst, while the switches were trained on random bursts on 8 wires. `calibrate.py` finds how many wires a line should drive. Each digit has its own signal, so a blank digit is not stored.
- **Counter.** Two items are different if at least 8 digits differ. Codes that are merely similar therefore count as the same, which a real ear will need.

Nothing is trained. The switches and comparators come from experiments 07 and 08.

## What is measured

| Question | Measurement |
|---|---|
| Does the central system work with a module that it does not know? | Store, hold and recall with ear A |
| Can the module be swapped? | The same with ear B, which has other codes |
| What does the counter change? | Ear A with a counter that reacts to one digit |
| How alike must two codes be? | Pairs of codes that differ in 0 to 32 digits |
| Can the module be removed? | Take the ear out, recall, put it back and send one more item |

The second port stays empty in every test.

A blank digit leaves the previous digit in the memory. Clearing it would need a switch that can forget on request.

## Run

From the repository root, after experiments 07 and 08:

```bash
python experiments/12_plug_in/calibrate.py
python experiments/12_plug_in/evaluate.py
python experiments/12_plug_in/plot.py
```

## Results

### Matching the port to the switches

![Single digits stored and compared correctly, by number of wires](figures/calibration.png)

One wire is too weak to store anything, and two are unreliable. From three wires on, at least 99.7% of the digits are correct. The calibration takes the smallest of the best numbers, which is 3.

### Plugging in, and swapping

![Store, hold and recall with both ears and with the strict counter](figures/ears.png)

| Correct | Store | Hold | Recall, single digits | Recall, word recognized |
|---|---|---|---|---|
| Ear A | 99.6% | 99.6% | 99.3% | 98.8% |
| Ear B, other codes | 99.6% | 99.6% | 99.3% | 98.8% |
| Ear A, counter reacts to one digit | 99.6% | 99.6% | 99.3% | 98.8% |

A recalled word counts as recognized if its code is the nearest of the 20 codes.

The three rows agree because the port has no noise. All digits arrive in clean bursts and are handled equally well, whatever the code. The remaining errors come from the instructions, whose cues are noisy: a wrong instruction affects the whole item.

### Removing

| | Recalled digits | False answers while unplugged | Item sent afterwards |
|---|---|---|---|
| Ear always plugged in | 100.0% | 0.0% | 100.0% |
| Ear removed, then put back | 100.0% | 0.0% | 100.0% |

These are 50 trials. The memory keeps its item without the ear, and the ear works again as soon as it is back.

### How alike two codes must be

![How often two codes count as different, by the digits in which they differ](figures/tolerance.png)

Up to 7 differing digits, two codes never count as different. From 8 on, they do in at least 99.3% of trials. The strict counter reacts to a single digit.

### One trial

![Lines from the ear, memory, answer and lines sent out in one trial](figures/stream.png)

The memory keeps word B while word C arrives, and the recall sends the code of word B through the output port.

## Conclusions

- The central system works with a module that it knows only through the port. The module can be swapped and removed during a run, with no change to the rest.
- The port carries any code. What the digits mean is up to the modules.
- The counter sets how similar two codes must be to count as the same. Recordings of one word have to differ in fewer than 8 digits.

## Limits

- The ear is a stand-in with clean codes. A real one will send codes that vary.
- Three wires lie next to a number that is too weak. Less regular bursts may need a larger one.
- One sense at a time. Two items that arrive together would mix.
- Blank digits keep their previous value.
- Reader, counter, writer and gates are set by hand.
