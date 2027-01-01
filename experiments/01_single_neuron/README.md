# 01 · Single neuron

How do input strength and leak control when a neuron spikes?

## Design

```mermaid
flowchart LR
    A[Constant input] --> N((LIF neuron))
    B[Two pulses, 10 steps apart] --> N
    C[Range of constant inputs] --> N
    N --> D[Membrane potential and spikes]
    N --> E[Firing rate]
```

| Panel | Varied | Fixed |
|---|---|---|
| a | Input: 0.9× and 1.5× the minimum current | Time constant 20 |
| b | Time constant: 5, 20, 80 | Two pulses of 0.65 |
| c | Input from 0 to 0.4; time constant 5, 20, 80 | 2000 steps per run |

The threshold is 1 throughout, and the simulation is deterministic.

## Run

```bash
python experiments/01_single_neuron/run.py
python experiments/01_single_neuron/plot.py
```

## Results

![Membrane potential, pulse response and firing rate of a LIF neuron](figures/single_neuron.png)

Vertical ticks mark spikes. The membrane is shown after the reset, so a spike appears as a drop.

- **a.** At 0.9× the minimum current the potential settles at 0.9 and the neuron stays silent. At 1.5× it spikes 6 times in 150 steps.
- **b.** With a time constant of 5, most of the first pulse has leaked away when the second arrives, and nothing happens. With 20 or 80, enough remains for the second pulse to trigger a spike.
- **c.** A faster leak needs more input before the first spike. The small steps in the curves come from the whole number of time steps between spikes.

Panel b is the basis of a memory module: a neuron's time constant limits how far apart two events can be and still interact.
