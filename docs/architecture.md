# Architecture

## Packages

Arrows point to what each package imports. The network depends on nothing else, and tasks know nothing about networks. `tests/structure/` enforces this.

```mermaid
flowchart LR
    E[experiments] --> T[training]
    E --> K[tasks]
    E --> M[modsnn]
    T --> K
    T --> M
```

## Class hierarchy

Every level implements `Component`: it takes inputs and a state, and returns spikes and the next state. The simulation loop therefore runs a neuron, a module or a full network in the same way.

```mermaid
classDiagram
    class Component {
        <<abstract>>
        in_size
        out_size
        initial_state(batch_size)
        forward(inputs, state)
    }
    class Neuron {
        <<abstract>>
        size
    }
    class SpikingModule {
        <<abstract>>
        freeze()
    }
    class Connection {
        source
        target
        gate
    }
    Component <|-- Neuron
    Component <|-- SpikingModule
    Component <|-- Network
    Component <|-- Bank
    Network <|-- MemoryBlock
    Bank o-- Component
    Component <|-- MatchUnit
    MatchUnit o-- Component
    Component <|-- Router
    Router o-- Bank
    Component <|-- CuedSelector
    CuedSelector o-- MatchUnit
    Neuron <|-- LIFNeuron
    SpikingModule <|-- FeedforwardModule
    FeedforwardModule o-- Neuron
    Network o-- Component
    Network o-- Connection
```

State is passed explicitly, so components hold only parameters and one trained module can appear in several networks.

## Time

Spikes take one time step to cross a connection. All components update together, so loops need no special handling. A signal reaches the output after as many steps as there are connections on its path.

```mermaid
sequenceDiagram
    participant A as First module
    participant C as Connection
    participant B as Second module
    Note over A: step t
    A->>C: spikes
    Note over C: multiplied by the gate
    Note over B: step t + 1
    C->>B: gated spikes
```

## Gates

Each connection has a gate between 0 (blocked) and 1 (open). Changing gates rewires a network without changing any trained weights.

## Copies

`Bank` runs several copies of one block side by side. Each copy reads its own share of the input and keeps its own state, and all of them use the same weights. A trained block can therefore be copied any number of times without training.

## Routing by activity

`Router` puts copies of a block behind gates and lets a selector open them. The selector is a spiking component with one output neuron per copy, so the activity of one block decides which other blocks receive the input.

`CuedSelector` lets a cue decide how a selector behaves. A match unit holds the current rule and detects when it changes, and both act on a turn-taker. In front of a `Router`, a brief cue therefore rewires the network until the next one.

## Extending

| To add | Subclass | Location |
|---|---|---|
| A neuron model | `Neuron` | `src/modsnn/neurons/` |
| A surrogate gradient | `SpikeFunction` | `src/modsnn/neurons/surrogate.py` |
| A module | `SpikingModule` | `src/modsnn/modules/` |
| A task | `Task` | `tasks/` |
| A loss | `torch.nn.Module` | `training/losses.py` |
