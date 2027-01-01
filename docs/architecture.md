# Architecture

## Packages

Arrows point to what each package imports. The network depends on nothing else, and tasks know nothing about networks. `tests/structure/` enforces this.

```mermaid
flowchart LR
    E[experiments] --> L[library]
    E --> T[training]
    E --> K[tasks]
    E --> D[datasets]
    E --> M[modsnn]
    T --> K
    T --> M
    L --> M
```

`datasets` downloads recorded data and reads it. It knows nothing about networks or tasks.

`library` holds the design of every trained block and loads its weights from the experiment that trained it. An experiment that trains a block and one that uses it therefore share the same design.

Inside `modsnn`, each part may import only certain others:

```mermaid
flowchart LR
    C[core] --> N[neurons] --> O[modules] --> W[networks]
    C --> P[ports]
    W --> S[central]
    W --> E[peripherals]
    P --> S
    P --> E
```

Here arrows point to what may use a part.

`networks` is generic wiring and does not know what a network is for. `central` holds the memory, the comparison and the instructions that control them. `peripherals` holds the modules that plug into it. These two may not import each other, and share only `ports`.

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
    Component <|-- GatedUnit
    GatedUnit o-- Component
    Component <|-- InstructedMemory
    InstructedMemory o-- Bank
    Component <|-- CentralSystem
    CentralSystem o-- Bank
    Component <|-- Body
    Body o-- Component
    Component <|-- PortWriter
    Component <|-- FakeEar
    Network <|-- Ear
    Ear o-- Listeners
    Ear o-- CodeLayer
    Component <|-- Listeners
    Component <|-- CodeLayer
    Listeners o-- RecurrentModule
    Neuron <|-- LIFNeuron
    SpikingModule <|-- FeedforwardModule
    SpikingModule <|-- RecurrentModule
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

## Storing, holding and recalling

`GatedUnit` puts a gate in front of the memory of a match unit. With the gate closed, inputs are still compared and no longer stored. `InstructedMemory` joins one such unit per group with two switches that keep the current instruction. They control the gate to the memory and the gate that lets its content out.

## Plugging modules in

`Port` defines the lines between a peripheral and the central system. `Body` holds a central system and connects peripherals to its ports. They can be plugged in and out between two steps of a simulation, and an empty port is silent. The central system sees digits and never learns which module sent them.

## Hearing

`Listeners` splits the bands of a sound among groups of recurrent neurons. `CodeLayer` adds up their spikes into one sum per digit, and the sign of a sum is the digit. `Ear` connects the two. It is trained by itself, and does not know the port or the central system.

## Extending

| To add | Subclass | Location |
|---|---|---|
| A neuron model | `Neuron` | `src/modsnn/neurons/` |
| A surrogate gradient | `SpikeFunction` | `src/modsnn/neurons/surrogate.py` |
| A module | `SpikingModule` | `src/modsnn/modules/` |
| Part of the central system | `Component` | `src/modsnn/central/` |
| A sense | `Component` with `out_size` equal to `Port.size` | `src/modsnn/peripherals/` |
| A task | `Task` | `tasks/<kind of input>/` |
| A trained block to reuse | a design and a loader | `library/` |
| A loss | `torch.nn.Module` | `training/losses.py` |
