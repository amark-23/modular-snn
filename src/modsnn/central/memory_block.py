from collections.abc import Callable

from modsnn.modules import FeedforwardModule, RecurrentModule
from modsnn.networks.connection import Connection
from modsnn.networks.network import Network
from modsnn.neurons import Neuron


class MemoryBlock(Network):
    """A recurrent store connected to a readout that shows what the store holds."""

    def __init__(
        self, in_size: int, store_size: int, out_size: int, neurons: Callable[[int], Neuron]
    ) -> None:
        """neurons creates a neuron population of the given size."""
        super().__init__(
            components={
                "store": RecurrentModule(in_size, neurons(store_size)),
                "readout": FeedforwardModule(store_size, neurons(out_size)),
            },
            connections=[Connection("store", "readout")],
            input_to="store",
            output_from="readout",
        )

    def cut_loop(self) -> None:
        """Permanently remove the connections between the store neurons."""
        self.components["store"].cut_loop()
