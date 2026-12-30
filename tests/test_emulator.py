from dataclasses import replace

import gme
import numpy as np
import pytest
from pyodide.ffi import JsBuffer

from gen2smw.emulator import render_note
from gen2smw.reading import fm_notes, vgm
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.held_sound import Change
from gen2smw.reading.ym2612 import Patch

# Attenuation is second. The loudest operator you hear has 0, because the note's own is taken out.
PATCH = Patch(algorithm=4, feedback=5, vibrato=2, tremolo=1, operators=(
    (1, 20, 2, 3, 4, 5, 8), (7, 0, 8, 9, 10, 11, 12), (13, 30, 14, 15, 16, 17, 10), (19, 5, 21, 22, 23, 24, 15)))


def played(note: Note, monkeypatch: pytest.MonkeyPatch) -> Note:
    """What the emulator gets if it has to play a note for half a second."""
    sent = []

    def render(file: bytes, rate: int, length: int) -> JsBuffer:
        sent.append(file)
        return JsBuffer(np.zeros(2 * length))

    monkeypatch.setattr(gme, "render", render)
    render_note(note, held=0.5, seconds=1)
    [note] = fm_notes.read(vgm.read(sent[0]))
    return note


def test_the_emulator_gets_the_same_note(monkeypatch: pytest.MonkeyPatch) -> None:
    note = played(Note(3, 0, 0, ((0, 440.0),), 4, PATCH, attenuation=9, lfo=8), monkeypatch)
    assert (note.patch, note.attenuation, note.octave, note.lfo) == (PATCH, 9, 4, 8)
    assert note.hz == pytest.approx(440, rel=0.001)
    assert note.end / vgm.RATE == pytest.approx(0.5, rel=0.001)


def test_the_emulator_gets_all_pitches_of_a_note(monkeypatch: pytest.MonkeyPatch) -> None:
    slide = (0, 440.0), (4410, 1700.0), (8820, 100.0)
    note = played(Note(3, 0, 0, slide, 4, PATCH, attenuation=9, lfo=8), monkeypatch)
    assert [hz for _, hz in note.pitches] == pytest.approx([440, 1700, 100], rel=0.002)
    assert [time for time, _ in note.pitches] == pytest.approx([0, 4410, 8820], abs=5)


NOTE = Note(3, 0, 0, ((0, 440.0),), 4, PATCH, attenuation=9, lfo=8)


def test_the_emulator_gets_the_changes_of_a_note(monkeypatch: pytest.MonkeyPatch) -> None:
    other = replace(PATCH, algorithm=7, feedback=2, operators=tuple((*settings[:1], 0, *settings[2:])
                                                                    for settings in PATCH.operators))
    note = played(replace(NOTE, changes=(Change(4410, other, 8), Change(8820, PATCH, 8))), monkeypatch)
    assert [change.patch for change in note.changes] == [other, PATCH]
    assert [change.after for change in note.changes] == pytest.approx([4410, 8820], abs=5)


def test_the_emulator_gets_operators_that_start_later(monkeypatch: pytest.MonkeyPatch) -> None:
    first = replace(PATCH, operators=((), *PATCH.operators[1:]))
    note = played(replace(NOTE, patch=first, changes=(Change(4410, PATCH, 8, struck=1),)), monkeypatch)
    [change] = note.changes
    assert (note.patch, change.patch, change.struck) == (first, PATCH, 1)


def test_the_emulator_gets_a_note_that_a_timer_plays(monkeypatch: pytest.MonkeyPatch) -> None:
    pitches = (4, 440.0), (5, 880.0), (5, 1100.0), (5, 1500.0)
    timed = replace(NOTE, patch=replace(PATCH, apart=(0.0, 12.0, 15.9, 21.2)), operator_pitches=pitches)
    note = played(timed, monkeypatch)
    assert note.patch.is_timed
    assert note.hz == pytest.approx(440, rel=0.01)
    assert [hz for _, hz in note.operator_pitches] == pytest.approx([440, 880, 1100, 1500], rel=0.002)


def test_a_note_that_goes_on_is_heard_from_there(monkeypatch: pytest.MonkeyPatch) -> None:
    lengths = []
    monkeypatch.setattr(gme, "render", lambda file, rate, length: lengths.append(length) or JsBuffer(np.zeros(2 * length)))
    waves = [render_note(replace(NOTE, since=since), held=0.5, seconds=1) for since in (0, vgm.RATE)]
    assert lengths[1] == pytest.approx(2 * lengths[0], abs=5)
    assert len(waves[0]) == pytest.approx(len(waves[1]), abs=5)
