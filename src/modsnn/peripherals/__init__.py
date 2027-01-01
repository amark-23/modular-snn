"""Modules that plug into a port, and the parts they are made of."""

from modsnn.peripherals.code_layer import CodeLayer
from modsnn.peripherals.ear import Ear, Heard
from modsnn.peripherals.fake_ear import FakeEar, FakeEarState
from modsnn.peripherals.listeners import Listeners

__all__ = ["CodeLayer", "Ear", "FakeEar", "FakeEarState", "Heard", "Listeners"]
