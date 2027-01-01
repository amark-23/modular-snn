import torch

from modsnn.central import PortReader
from modsnn.ports import Port

PORT = Port(digits=3)


def wires(ready: float) -> torch.Tensor:
    """(digits, [value wires, signal wires]) for the digits on, off and blank."""
    lines = torch.zeros(1, PORT.size)
    lines[0, [0, 4]] = 1.0
    lines[0, PORT.ready] = ready
    return PortReader(PORT, channels=4, fan_out=2)(lines).reshape(3, 8)


def test_digits_drive_their_own_wires():
    on, off, blank = wires(ready=1.0).tolist()

    assert on == [1, 1, 0, 0, 1, 1, 0, 0]
    assert off == [0, 0, 0, 0, 1, 1, 0, 0]
    assert blank == [0] * 8


def test_nothing_is_read_without_ready():
    assert wires(ready=0.0).sum() == 0
