"""Which piece of a held sound is repeated."""

import numpy as np

from gen2smw.emulator import SNES_RATE
from gen2smw.instruments import sample


def _tone(level):
    """A tone with one overtone, at a level in dB for each moment."""
    time = np.arange(len(level)) / SNES_RATE
    return (np.sin(2 * np.pi * 100 * time) + .5 * np.sin(2 * np.pi * 200 * time)) * 10 ** (level / 20) / 2


def test_a_sound_that_swells_again_is_looped():
    time = np.arange(6 * SNES_RATE) / SNES_RATE
    level = -6 + 6 * np.cos(2 * np.pi * time / 3)  # volume commands follow that, so the sample needn't
    made = sample.make(_tone(level), 6, hz=100)
    assert made.loop is not None and len(made.wave) / made.rate < 1


def test_the_loop_is_a_turn_of_the_envelope_rather_than_of_the_vibrato():
    time = np.arange(3 * SNES_RATE) / SNES_RATE
    made = sample.make(_tone(-12 * (time / .32 % 1)), 3, hz=100, repeating=True, wobble=.26)
    assert abs((len(made.wave) - made.loop) / made.rate - .32) < .01


def test_the_chip_fades_by_itself_where_it_can():
    made = sample.make(_tone(-8 * np.arange(4 * SNES_RATE) / SNES_RATE), 4, hz=100)
    assert made.loop is not None and made.sustain > 0
