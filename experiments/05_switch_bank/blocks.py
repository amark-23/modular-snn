"""The switch, and banks of copies of it."""

from modsnn.central import MemoryBlock
from modsnn.networks import Bank
from modsnn.neurons import FastSigmoid, LIFNeuron
from tasks.memory import StoreRecallTask


def build_switch(task: StoreRecallTask, settings: dict) -> MemoryBlock:
    def neurons(size: int) -> LIFNeuron:
        return LIFNeuron(
            size=size,
            time_constant=settings["time_constant"],
            spike_function=FastSigmoid(settings["surrogate_slope"]),
        )

    return MemoryBlock(task.in_size, settings["store_neurons"], task.out_size, neurons)


def build_bank(switch: MemoryBlock, copies: int, task: StoreRecallTask) -> Bank:
    """Every copy reads one input group. The recall signal goes to all of them."""
    return Bank(switch, copies, shared_size=task.channels_per_group)
