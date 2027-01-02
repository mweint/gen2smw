"""One recording serves the notes that it can play with their own timbre."""
from dataclasses import replace

import numpy as np

from gen2smw.emulator import SNES_RATE
from gen2smw.instruments import record, sample

SECONDS = np.arange(6400) / 32000


def _note(part, hz, partials):
    wave = sum(level * np.sin(2 * np.pi * hz * n * SECONDS) for n, level in partials.items() if hz * n < 16000)
    return replace(part, audio=wave.astype('f'), source=replace(part.source, pitches=((0, hz),)))


def test_recording_holds_nothing_that_would_fold_back(song):
    low, high = [_note(song.parts[0], hz, {1: 1}) for hz in (200, 1600)]
    assert record._top([low, high], 200) == 2000  # the high note plays it eight times as fast
    wave = np.sin(2 * np.pi * 1000 * SECONDS) + np.sin(2 * np.pi * 3000 * SECONDS)
    steady = slice(len(wave) // 4, -len(wave) // 4)  # away from the edges, where a sound is never this pure
    np.testing.assert_allclose(record._limit(wave, 2000)[steady], np.sin(2 * np.pi * 1000 * SECONDS)[steady], atol=.01)


def test_the_end_of_a_recording_does_not_leak_into_its_start():
    time = np.arange(SNES_RATE // 2) / SNES_RATE
    wave = np.sin(2 * np.pi * 1000 * time + 1) * (time > .1)  # starts late, and is cut off while it's loud
    for made in (record._limit(wave, 2000), sample._resample(wave, 3200, 8000, 3200)):
        assert abs(made[:len(made) // 20]).max() < .01


def test_sound_is_divided_if_the_limit_makes_low_notes_dull(song):
    bright = {1: .1, 24: 1}  # 4.8 kHz on the low note, more than it may keep for the high one
    notes = [_note(song.parts[0], hz, bright) for hz in (200, 1600)]
    assert [len(served) for served, *_ in record._ranges(notes)] == [1, 1]
    plain = [_note(song.parts[0], hz, {1: 1, 2: .5}) for hz in (200, 1600)]
    assert [len(served) for served, *_ in record._ranges(plain)] == [2]


def test_recording_pitch_is_the_one_with_the_closest_timbre(song):
    # Two notes alike and one between them and another: that one is closest to all, though it's not in the middle.
    notes = [_note(song.parts[0], hz, {1: 1, 4: level}) for hz, level in ((400, .75), (500, .5), (600, 1))]
    (served, hz, _), = record._ranges(notes)
    assert len(served) == 3 and hz == 400


def test_note_that_starts_silent_has_no_say(song):
    notes = [_note(song.parts[0], hz, {1: 1, 4: level}) for hz, level in ((300, 0), (400, .75), (500, .5), (600, 1))]
    silent = replace(notes[0], audio=np.zeros_like(notes[0].audio))
    assert [hz for _, hz, _ in record._ranges([silent, *notes[1:]])] == [400]


def test_a_sound_without_a_loop_is_recorded_high_enough_for_its_highest_note(song, monkeypatch):
    made = []

    def short(notes, middle, previous, lasts):
        made.append(record._hz(middle))
        return record.sample.Sample(b'', np.zeros(round(0.25 * 8000)), 8000, None, 0)

    monkeypatch.setattr(record, '_fm', short)
    notes = [_note(song.parts[0], hz, {1: 1, 4: level}) for hz, level in ((400, .75), (500, .5), (600, 1))]
    record.record(replace(song, parts=notes))
    assert made == [400, 500]  # the highest sounds for 0.2 s, and at 500 Hz it gets 0.208 of the 0.25 s


def test_the_chip_fade_lasts_as_long_as_the_slowest_note_is_heard(song, monkeypatch):
    # A high note is recorded, and a low one of the same sound takes a quarter longer to fade.
    time = np.arange(2 * 32000) / 32000
    part = song.parts[0]
    source = replace(part.source, end=part.source.start + 2 * record.RATE)
    low, high = [replace(part, source=replace(source, pitches=((0, hz),)),
                         audio=(np.sin(2 * np.pi * hz * time) * 10 ** (-fall * time / 20)).astype('f'))
                 for hz, fall in ((200, 20), (400, 25))]
    monkeypatch.setattr(record, '_struck', lambda notes: notes)
    monkeypatch.setattr(record, '_take', lambda *_: high.audio)
    made = record._fm([low, high], high, {low: None, high: None}, {low: 2., high: 2.})
    assert made.loop is not None
    heard = record.last_above(record.levels(low.audio), record.GONE) * record.STEP
    faded = 20 * np.log10(record.sample._held(heard, made.shape, made.sustain))
    assert faded > -record.GONE  # volume.py can only turn what the chip still plays
