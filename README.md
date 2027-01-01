# Modular SNN

Small spiking neural networks, each with one function, that connect through spikes and can be rewired for new tasks.

```mermaid
flowchart LR
    N[Neuron] -->|populates| M[Module] -->|connects into| W[Network]
    W -.->|can be nested in| W
```

## Setup

Requires Python 3.11 or later. The first `pip` line installs the CPU build of PyTorch.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[experiments,dev]"
pytest
```

## Layout

```
modular-snn/
├── src/modsnn/     the network
│   ├── core/         Component contract and simulation loop
│   ├── neurons/      neuron models and surrogate gradients
│   ├── modules/      trainable modules built from neurons
│   ├── networks/     generic wiring: connections, gates, copies, routing
│   ├── ports/        the plug that modules share, and the body they plug into
│   ├── central/      memory, comparison and instructions
│   └── peripherals/  modules that plug into a port, one file each
├── library/        trained blocks: their design, and loading their weights
├── datasets/       recorded data: download and read
├── tasks/          what the network is asked to do, by kind of input
│   ├── audio/        recorded words
│   └── memory/       patterns to store, compare, hold and recall
├── training/       how it learns: trainer, loss, evaluation
├── experiments/    one question per folder
├── tests/          one subfolder per package
├── docs/           architecture, concepts and diagrams
└── data/           downloaded files, not in git
```

Each experiment folder contains:

| File | Purpose |
|---|---|
| `config.yaml` | Every setting |
| `run.py` | Computes and saves data |
| `train.py`, `evaluate.py` | Replace `run.py` where training takes minutes |
| `check.py` | Validates the experiment's assumptions, where needed |
| `plot.py` | Draws figures from saved data |
| `README.md` | Design, results and conclusions |

## Documentation

- [Architecture](docs/architecture.md)
- [The LIF neuron](docs/concepts/lif_neuron.md)
- [The spiking module](docs/concepts/spiking_module.md)

## Experiments

| | Question |
|---|---|
| [01](experiments/01_single_neuron/README.md) | How do input strength and leak control when a neuron spikes? |
| [02](experiments/02_spike_order/README.md) | How long a gap can a module bridge with its leak alone? |
| [03](experiments/03_recurrent_memory/README.md) | Can a loop remember for longer than the neurons in it? |
| [04](experiments/04_store_recall/README.md) | Can a memory hold any pattern and give it back on request? |
| [05](experiments/05_switch_bank/README.md) | Can copies of one small trained block replace a larger one? |
| [06](experiments/06_same_different/README.md) | Can trained blocks be combined to answer a question none was trained on? |
| [07](experiments/07_fast_switch/README.md) | Can a switch answer promptly and be rewritten? |
| [08](experiments/08_pattern_stream/README.md) | Can the blocks compare each pattern in a stream with the one before? |
| [09](experiments/09_two_back/README.md) | Can trained blocks be rewired for a new task without training them again? |
| [10](experiments/10_cued_rules/README.md) | Can a cue switch one network between two tasks? |
| [11](experiments/11_hold_recall/README.md) | Can a cue protect a memory and read it out? |
| [12](experiments/12_plug_in/README.md) | Can a module be plugged in, swapped and removed without any change to the rest? |
| [13](experiments/13_spoken_digits/README.md) | How alike are two recordings of one word, before any learning? |
| [14](experiments/14_real_ear/README.md) | Can an ear learn one code per word, whoever speaks? |
