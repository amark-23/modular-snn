from typing import Self

from modsnn.core import Component


class SpikingModule(Component):
    """A trainable unit with one function. It receives spikes and emits spikes."""

    def freeze(self) -> Self:
        """Stop training this module, so that it can be reused unchanged."""
        return self.requires_grad_(False)
