import torch
from torch import Tensor, nn

from modsnn.ports import Port


class PortReader(nn.Module):
    """Turns the lines of a port into the wires that the switches read. Set by hand.

    Each digit gets its own value wires and its own signal wires. The signal is active
    when the digit is on or off, so a blank digit is not stored. One line drives only
    fan_out of the wires, because it spikes more regularly than the bursts that the
    switches were trained on.
    """

    def __init__(self, port: Port, channels: int, fan_out: int) -> None:
        """channels is the number of value wires, and of signal wires, of one switch."""
        super().__init__()
        if not 1 <= fan_out <= channels:
            raise ValueError("fan_out must be between 1 and channels")
        self.port = port
        driven = torch.zeros(channels)
        driven[:fan_out] = 1.0
        self.register_buffer("driven", driven)

    def forward(self, lines: Tensor) -> Tensor:
        """lines is (batch, port.size). Returns (batch, digits * 2 * channels)."""
        ready = lines[:, self.port.ready : self.port.ready + 1]
        on, off = lines[:, self.port.on] * ready, lines[:, self.port.off] * ready
        value, signal = on.unsqueeze(2) * self.driven, (on + off).unsqueeze(2) * self.driven
        return torch.cat([value, signal], dim=2).flatten(start_dim=1)
