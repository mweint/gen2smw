"""Key-ons that a listener doesn't hear as attacks."""

from dataclasses import replace

import numpy as np
import pytest

from gen2smw import emulator
from gen2smw.instruments import record
from gen2smw.instruments.power import levels
from gen2smw.reading import fm, slurs, ym2612 as ym
from gen2smw.reading.song import Part
from gen2smw.reading.vgm import RATE

LOUD = np.zeros(100)  # the level of a song that covers what's left between strikes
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


def test_a_sound_that_the_chip_strikes_again_is_a_note_each_time():
    part = _part(0, 220.0)
    time = np.arange(len(part.audio)) / emulator.SNES_RATE
    pulsing = replace(part, audio=part.audio * ((time < .08) | (time >= .15)))
    assert list(slurs.split([pulsing], LOUD)) == [pulsing]  # the game's own tremolo or a short break isn't the chip's
    patch = replace(PATCH, operators=((0,) * (len(ym.OPERATOR_REGISTERS) - 1) + (ym.REPEATS,),) * 4)
    note = replace(pulsing, source=replace(part.source, patch=patch, pitches=((0, 220.0), (RATE // 5, 262.0))))
    flutter = replace(note, audio=part.audio * (time % .06 < .03))
    assert list(slurs.split([flutter], LOUD)) == [flutter]
    first, second = slurs.split([note], LOUD)
    assert (first.start, second.start) == (0, pytest.approx(.15 * RATE, abs=RATE // 100))
    assert first.held == pytest.approx(.08, abs=.011) and second.held == pytest.approx(.1, abs=.011)
    assert first.source.since == 0 and second.source.since == second.source.start
    assert len(first.audio) + len(second.audio) == len(note.audio)
    assert second.pitches == ((second.source.start, 220.0), (RATE // 5, 262.0))


def test_what_is_left_between_strikes_lasts_until_the_next_one_if_it_is_heard():
    part = _part(0, 220.0)
    time = np.arange(len(part.audio)) / emulator.SNES_RATE
    quiet = replace(part, audio=part.audio * np.where((time < .08) | (time >= .15), 1, .03),
                    source=replace(part.source, patch=replace(PATCH, operators=((0,) * (len(ym.OPERATOR_REGISTERS) - 1) + (ym.REPEATS,),) * 4)))
    assert next(slurs.split([quiet], LOUD)).held == pytest.approx(.08, abs=.011)
    alone = levels(quiet.audio)
    first, second = slurs.split([quiet], alone)
    assert first.source.end == second.source.start
