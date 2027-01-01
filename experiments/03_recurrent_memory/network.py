"""The network under test: a memory module connected to an answer module."""

from modsnn.modules import FeedforwardModule, RecurrentModule
from modsnn.networks import Connection, Network
from modsnn.neurons import FastSigmoid, LIFNeuron

MEMORIES = {"loop": RecurrentModule, "no_loop": FeedforwardModule}


def build_network(memory: str, in_size: int, out_size: int, settings: dict) -> Network:
    def neurons(size: int) -> LIFNeuron:
        return LIFNeuron(
            size=size,
            time_constant=settings["time_constant"],
            spike_function=FastSigmoid(settings["surrogate_slope"]),
        )

    size = settings["memory_neurons"]
    return Network(
        components={
            "memory": MEMORIES[memory](in_size, neurons(size)),
            "answer": FeedforwardModule(size, neurons(out_size)),
        },
        connections=[Connection("memory", "answer")],
        input_to="memory",
        output_from="answer",
    )
