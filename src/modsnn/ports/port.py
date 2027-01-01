from dataclasses import dataclass


@dataclass(frozen=True)
class Port:
    """The lines between a peripheral and the central system. Each line carries spikes.

    Every digit has an on line and an off line. A digit whose two lines are both silent
    is blank: the sender does not know it. The ready line marks the steps at which the
    digits are to be read. A port without spikes has nothing to say.

    Order of the lines: on of every digit, off of every digit, ready, last, details.
    The last line marks the final item of a sequence. Details are free for information
    that only the sender and some receivers understand.
    """

    digits: int
    details: int = 0
    burst_steps: int = 5  # steps for which one item is sent

    @property
    def size(self) -> int:
        return 2 * self.digits + 2 + self.details

    @property
    def on(self) -> slice:
        return slice(0, self.digits)

    @property
    def off(self) -> slice:
        return slice(self.digits, 2 * self.digits)

    @property
    def ready(self) -> int:
        return 2 * self.digits

    @property
    def last(self) -> int:
        return 2 * self.digits + 1
