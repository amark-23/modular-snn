import pytest
import torch

from modsnn.modules import RecurrentModule
from modsnn.neurons import LIFNeuron
from modsnn.peripherals import CodeLayer, Ear, Listeners


def make_listeners() -> Listeners:
    torch.manual_seed(0)
    return Listeners([RecurrentModule(2, LIFNeuron(3)), RecurrentModule(4, LIFNeuron(5))])


def test_groups_hear_only_their_own_inputs():
    listeners = make_listeners()
    state = listeners.initial_state(1)
    quiet, loud = torch.zeros(1, 6), torch.zeros(1, 6)
    loud[0, 2:] = 1.0

    _, without = listeners(quiet, state)
    _, with_sound = listeners(loud, state)

    assert torch.equal(without[0].neuron, with_sound[0].neuron)
    assert not torch.equal(without[1].neuron, with_sound[1].neuron)


def test_strengths_bring_quiet_groups_to_the_same_level():
    listeners = make_listeners()
    inputs = torch.cat([torch.full((10, 2), 0.1), torch.full((10, 4), 5.0)], dim=1)

    listeners.match_strengths(inputs, level=0.5)

    assert listeners.strengths.tolist() == pytest.approx([5.0, 0.1])


def test_codes_do_not_depend_on_how_many_are_heard_at_once():
    listeners = make_listeners()
    ear = Ear(listeners, CodeLayer(listeners.out_size, digits=7, time_constant=50))
    sounds = torch.randint(0, 5, (20, 9, 6))

    together, apart = ear.hear(sounds), ear.hear(sounds, at_once=2)

    assert together.codes.shape == (9, 7)
    assert torch.equal(together.codes, apart.codes)
