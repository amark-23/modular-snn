"""The memory block: a recurrent store and a readout that returns the stored pattern."""

from modsnn.modules import FeedforwardModule, RecurrentModule
from modsnn.networks import Connection, Network
from modsnn.neurons import FastSigmoid, LIFNeuron


def build_memory(in_size: int, out_size: int, settings: dict) -> Network:
    def neurons(size: int) -> LIFNeuron:
        return LIFNeuron(
            size=size,
            time_constant=settings["time_constant"],
            spike_function=FastSigmoid(settings["surrogate_slope"]),
        )

    size = settings["memory_neurons"]
    return Network(
        components={
            "store": RecurrentModule(in_size, neurons(size)),
            "readout": FeedforwardModule(size, neurons(out_size)),
        },
        connections=[Connection("store", "readout")],
        input_to="store",
        output_from="readout",
    )
