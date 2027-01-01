from dataclasses import dataclass

import torch
from torch import Tensor

from modsnn.core import Component
from modsnn.ports import Port, PortWriter, WriterState


@dataclass(frozen=True)
class FakeEarState:
    code: Tensor  # the code being sent, (batch, digits)
    writer: WriterState


class FakeEar(Component):
    """Stands in for an ear: every word has a fixed code, and nothing is heard or learned.

    It has one input channel per word. A spike there sends the word's code once.
    """

    BLANK = -1

    def __init__(self, codes: Tensor, port: Port) -> None:
        """codes is (words, digits) with 1 for on, 0 for off and BLANK for unknown."""
        if codes.shape[1] != port.digits:
            raise ValueError("a code must have as many digits as the port")
        super().__init__(in_size=len(codes), out_size=port.size)
        self.register_buffer("codes", codes.float())
        self.writer = PortWriter(port)

    def initial_state(self, batch_size: int) -> FakeEarState:
        blank = self.codes.new_full((batch_size, self.codes.shape[1]), self.BLANK)
        return FakeEarState(code=blank, writer=self.writer.initial_state(batch_size))

    def forward(self, inputs: Tensor, state: FakeEarState) -> tuple[Tensor, FakeEarState]:
        heard, word = inputs.max(dim=1, keepdim=True)
        code = torch.where(heard > 0, self.codes[word.squeeze(1)], state.code)
        on, off = (code == 1).to(inputs.dtype), (code == 0).to(inputs.dtype)
        lines, writer = self.writer(torch.cat([on, off, heard], dim=1), state.writer)
        return lines, FakeEarState(code, writer)
