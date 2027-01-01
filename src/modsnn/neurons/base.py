from modsnn.core import Component


class Neuron(Component):
    """A population of independent neurons: one input current and one spike output each."""

    def __init__(self, size: int) -> None:
        super().__init__(in_size=size, out_size=size)
        self.size = size
