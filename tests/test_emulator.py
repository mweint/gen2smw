from dataclasses import replace

import gme
import numpy as np
import pytest
from pyodide.ffi import JsBuffer

from gen2smw.emulator import SNES_RATE, SQUARE_SAMPLES, render, render_drum, render_loop, render_note
from gen2smw.reading import fm_notes, sn76489, vgm, ym2612
from gen2smw.reading.drums import Drum
from gen2smw.reading.fm_notes import Before, Note
from gen2smw.reading.held_sound import Change
from gen2smw.reading.vgm import Command, Log
from gen2smw.reading.ym2612 import Patch, Speakers


def drum_log(*writes: tuple[int, int, int]) -> Log:
    """A second with a drum that isn't stored, after some writes to the chips."""
    samples = [Command(5 * step, 0, ym2612.DAC, 64 + step * 37 % 128) for step in range(2000)]
    return Log((Command(0, 0, ym2612.DAC_ON, 0x80), *(Command(0, *write) for write in writes), *samples), vgm.RATE)


def test_drums_are_only_heard_in_their_speaker() -> None:
    """The stand-in for the emulator plays them in both, like the real one."""
    left, right = render_loop(drum_log((1, ym2612.PANNING + 2, Speakers.LEFT))).T
    assert abs(left).max() > 0.1
    assert abs(right).max() == pytest.approx(0)


def test_samples_on_the_square_wave_chip_are_heard() -> None:
    """The emulator leaves them out, so the FM chip plays them, but softer."""
    volume = sn76489.register_of(6, sn76489.VOLUME)
    log = Log(tuple(Command(5 * step, vgm.SQUARE, volume, 15 * (step // 100 % 2)) for step in range(2000)), vgm.RATE)
    samples = (render_loop(log) - render(log))[:, 0]
    whole_range = np.ptp(render(drum_log())[:, 0]) / 128 * 127  # drum_log only uses half of it
    assert np.ptp(samples[1000:6000]) == pytest.approx(SQUARE_SAMPLES * whole_range, rel=0.1)
    assert abs(samples[7500:]).max() < 0.001


@pytest.mark.parametrize(("voices", "loudness"), [(0, 1), (3, 3 * SQUARE_SAMPLES)])
def test_a_drum_is_rendered_at_its_own_speed(voices: int, loudness: float) -> None:
    drum = Drum(bytes([28] * 1000 + [228] * 1000), 4000, voices)
    wave = render_drum(drum)
    assert len(wave) / SNES_RATE == pytest.approx(0.5)
    low, high = wave[1000:7000].mean(), wave[9000:15000].mean()
    assert -low == pytest.approx(high, rel=0.01)
    assert high == pytest.approx(80 * 100 * 2 ** 0.5 / 32768 * loudness, rel=0.01)

# Attenuation is second. The loudest operator you hear has 0, because the note's own is taken out.
PATCH = Patch(algorithm=4, feedback=5, vibrato=2, tremolo=1, operators=(
    (1, 20, 2, 3, 4, 5, 8), (7, 0, 8, 9, 10, 11, 12), (13, 30, 14, 15, 16, 17, 10), (19, 5, 21, 22, 23, 24, 15)))


@pytest.fixture(autouse=True)
def _nothing_is_remembered() -> None:
    render_note.cache_clear()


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


def test_the_emulator_gets_all_notes_before_a_note(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = []

    def render(file: bytes, rate: int, length: int) -> JsBuffer:
        sent.append(file)
        return JsBuffer(np.zeros(2 * length))

    monkeypatch.setattr(gme, "render", render)
    other = replace(PATCH, algorithm=7, feedback=2)
    render_note(replace(NOTE, before=Before(2, 0.5, earlier=Before(1, 0.25, other))), held=0.5, seconds=1)
    notes = fm_notes.read(vgm.read(sent[0]))
    assert [round(note.start / vgm.RATE, 2) for note in notes] == [0, 1.25, 3.75]
    assert [round(note.end / vgm.RATE, 2) for note in notes] == [1, 3.25, 4.25]
    assert [note.patch.algorithm for note in notes] == [7, PATCH.algorithm, PATCH.algorithm]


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


def test_the_same_note_is_rendered_once(monkeypatch: pytest.MonkeyPatch) -> None:
    lengths = []
    monkeypatch.setattr(gme, "render", lambda file, rate, length: lengths.append(length) or JsBuffer(np.zeros(2 * length)))
    for held in 0.5, 0.5, 0.25:
        render_note(NOTE, held, seconds=1)
    assert len(lengths) == 2


def test_a_note_that_goes_on_is_heard_from_there(monkeypatch: pytest.MonkeyPatch) -> None:
    lengths = []
    monkeypatch.setattr(gme, "render", lambda file, rate, length: lengths.append(length) or JsBuffer(np.zeros(2 * length)))
    waves = [render_note(replace(NOTE, since=since), held=0.5, seconds=1) for since in (0, vgm.RATE)]
    assert lengths[1] == pytest.approx(2 * lengths[0], abs=5)
    assert len(waves[0]) == pytest.approx(len(waves[1]), abs=5)
