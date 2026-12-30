"""Record notes that slide far while they slide.

The S-DSP plays a sample slower further down. So the tone of a note that was recorded at one pitch changes too late
there, and once it loops it doesn't change at all. This recording is stretched to one pitch, so that it sounds like the
game's note again when the S-DSP slides it.
"""

from __future__ import annotations

import numpy as np
import scipy.signal as ss

from gen2smw.emulator import SNES_RATE, render_note
from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.listen import alone
from gen2smw.instruments.record import highest_top, short_ring, tune_to_notes, vibrato_of
from gen2smw.instruments.sample import whole
from gen2smw.instruments.volume import GONE, STEP, last_above, levels
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.vgm import RATE

SAME_SLIDE = 100  # cents that two slides can be apart at any time to share a recording
FINER = 4  # times as many samples while it's stretched


def slid_fm_instrument(notes: list[Note], tuning: float, gain: float, top: float) -> Instrument:
    """Make an instrument for notes that all slide alike. The other arguments are as in `fm_instrument`."""
    longest = alone(max(notes, key=_length))
    held, hz = longest.end / RATE, max(hz for _, hz in longest.pitches)
    ring = short_ring(longest, held, notes)
    wave = render_note(longest, held, held + ring)
    stretched = _at_one_pitch(wave, longest, hz)
    sample = whole(stretched, len(stretched) / SNES_RATE, gain, min(top, highest_top(notes, hz)))
    vibrato = vibrato_of(notes, ring)
    return Instrument(sample, *tune_to_notes(notes, tuning, hz, sample.rate, vibrato), ring=ring, vibrato=vibrato,
                      audible_seconds=(last_above(levels(wave), GONE) + 1) * STEP, recorded_hz=hz)


def by_slide(notes: list[Note]) -> list[list[Note]]:
    """The notes that slide alike, together. The shorter ones only have to do what the longest one does until then."""
    alike: list[list[Note]] = []
    for note in sorted(notes, key=_length, reverse=True):
        same = next((others for others in alike if _slides_like(others[0], note)), None)
        if same:
            same.append(note)
        else:
            alike.append([note])
    return alike


def _length(note: Note) -> int:
    return note.end - note.start


def _slides_like(longer: Note, note: Note) -> bool:
    times = np.arange(0, _length(note), STEP * RATE)
    return bool(abs(_path(longer, times) - _path(note, times)).max(initial=0) <= SAME_SLIDE)


def _path(note: Note, times: np.ndarray) -> np.ndarray:
    """How many cents a note is from its first pitch, so many log steps after its start."""
    starts, pitches = np.array(note.pitches).T
    return 1200 * np.log2(pitches[np.searchsorted(starts - note.start, times, "right") - 1] / note.hz)


def _at_one_pitch(wave: np.ndarray, note: Note, hz: float) -> np.ndarray:
    """The recording of a note from `alone`, but faster wherever that is lower than `hz`."""
    starts, speeds = zip(*((time / RATE, pitch / hz) for time, pitch in note.pitches))
    changes = np.array([*starts, max(len(wave) / SNES_RATE, starts[-1])])
    places = np.append(0, np.cumsum(np.diff(changes) * speeds))
    rate = FINER * SNES_RATE
    seconds = np.interp(np.arange(round(places[-1] * rate)) / rate, places, changes)
    fine = ss.resample_poly(wave, FINER, 1)
    return ss.resample_poly(np.interp(seconds * rate, np.arange(len(fine)), fine), 1, FINER)
