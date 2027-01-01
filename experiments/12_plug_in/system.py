"""The central system and the fake ears of this experiment."""

import torch
from torch import Tensor

from library import CHANNELS, build_counter, load_comparator, load_switch
from modsnn.central import CentralSystem, GatedUnit
from modsnn.peripherals import FakeEar
from modsnn.ports import Body, Port

CUE_CHANNELS = 3 * CHANNELS  # value of hold, value of recall, signal
ANSWER_DELAY = 2  # steps from the ear to the comparators, and from them to the counter


def build_port(config: dict) -> Port:
    return Port(digits=config["port"]["digits"])


def build_body(fan_out: int, at_least: int, config: dict) -> Body:
    """A central system of trained blocks with empty ports."""
    port, num_ports = build_port(config), config["port"]["input_ports"]
    central = CentralSystem(
        switch=load_switch(),
        unit=GatedUnit(load_switch(), load_comparator()),
        counter=build_counter(port.digits, at_least),
        port=port,
        num_ports=num_ports,
        channels=CHANNELS,
        fan_out=fan_out,
    )
    return Body(central, port, num_ports)


def random_codes(seed: int, config: dict) -> Tensor:
    """One random code per word, (words, digits)."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(2, (config["words"], config["port"]["digits"]), generator=generator)


def build_ear(codes: Tensor, config: dict) -> FakeEar:
    return FakeEar(codes, build_port(config))
