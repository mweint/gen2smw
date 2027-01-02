"""Key-ons that a listener doesn't hear as attacks."""

from dataclasses import replace

import numpy as np
import pytest

from gen2smw import emulator
from gen2smw.instruments import record
from gen2smw.reading import fm, slurs, ym2612 as ym
from gen2smw.reading.song import Part
from gen2smw.reading.vgm import RATE

PATCH = ym.Patch(7, 0, 0, 0, ((0,) * len(ym.OPERATOR_REGISTERS),) * 4)


def _part(start, hz, attack=1.0):
    """A quarter second that goes from attack to 1 in level."""
    note = fm.Note(0, start, start + RATE // 4, PATCH, 4, ((start, hz),), ((start, 0),), ((start, 3),), 0)
    time = np.arange(emulator.SNES_RATE // 4) / emulator.SNES_RATE
    return Part(note, start, np.sin(2 * np.pi * hz * time) * np.linspace(attack, 1, len(time)))


def _render(level):
    return lambda log: np.full((round(log.length / RATE * emulator.SNES_RATE), 2), level)


def test_a_slow_attack_that_the_sound_before_covers_joins_the_notes(monkeypatch):
    monkeypatch.setattr(emulator, 'render', _render(0.01))  # from silence it would start softly
    first, second = _part(0, 220.0), _part(RATE // 4, 262.0)
    whole, = slurs.join([first, second], None, 735)
    assert [hz for _, hz in whole.pitches] == [220.0, 262.0]
    assert whole.held == 0.5 and len(whole.audio) == emulator.SNES_RATE // 2
    assert len(slurs.join([first, second], RATE // 4, 735)) == 2  # the loop comes back to the second


def test_an_attack_that_is_heard_stays_a_note(monkeypatch):
    monkeypatch.setattr(emulator, 'render', _render(0.7))  # a fast attack is as loud after silence
    assert len(slurs.join([_part(0, 220.0), _part(RATE // 4, 262.0)], None, 735)) == 2
    monkeypatch.setattr(emulator, 'render', _render(0.01))
    assert len(slurs.join([_part(0, 220.0), _part(RATE // 4, 262.0, attack=0.2)], None, 735)) == 2


def test_an_instrument_is_not_recorded_from_a_swallowed_note():
    notes = [_part(i * RATE // 4, 220.0) for i in range(4)]
    swallowed = Part(notes[2].source, notes[2].start, notes[2].audio * 0.03)
    assert swallowed not in record._struck([*notes[:2], notes[3]]) and len(record._struck([*notes[:2], swallowed, notes[3]])) == 3


def test_the_chips_own_swells_are_left_to_the_volume():
    repeating = (0, 0, 31, 7, 14, 79, 10)
    faster = (0, 0, 31, 10, 22, 79, 10)
    patch = replace(PATCH, algorithm=4, operators=(faster, repeating, faster, repeating))
    part = _part(0, 220.0)
    time = np.arange(len(part.audio)) / emulator.SNES_RATE

    def steady(loud):
        note = replace(part, audio=part.audio * loud, source=replace(part.source, patch=patch))
        return next(slurs.steady([note])).source.patch

    held = steady((time < .08) | (time >= .15))
    assert held.operators[0] == held.operators[2] == faster  # these move the tone
    assert held.operators[1] == held.operators[3] == (0, 0, 31, 0, 0, 15, 0)
    assert steady(time % .06 < .03) == patch  # a flutter is part of the sound
    assert steady(1) == patch


def test_what_the_chip_strikes_again_at_one_speed_is_notes():
    repeating, tremolo = (0, 0, 31, 10, 24, 79, 10), (0, 0, 31, 10 | 128, 24, 79, 10)
    patch = replace(PATCH, algorithm=4, operators=(tremolo, repeating, repeating, (0, 0, 31, 9, 31, 79, 0)))
    part = _part(0, 220.0)
    note = replace(part.source, patch=patch, pitches=((0, 220.0), (RATE // 10, 262.0)))
    time = np.arange(len(part.audio)) / emulator.SNES_RATE
    first, again = slurs.steady([replace(part, audio=part.audio * ((time < .08) | (time >= .15)), source=note)])
    assert first.source.patch == again.source.patch == patch
    assert (first.since, first.start, first.held) == (0, 0, pytest.approx(.08, abs=.011))
    assert again.since == again.start == again.source.start == pytest.approx(.15 * RATE, abs=.011 * RATE)
    assert again.source.end == part.source.end and [hz for _, hz in again.pitches] == [262.0]
    assert len(first.audio) + len(again.audio) == len(part.audio)
