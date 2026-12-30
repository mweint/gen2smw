"""Record one FM patch or drum and make a SNES instrument of it.

Every sample is stored at full strength; the instrument's volume brings it back to how loud it is in the game.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace

import numpy as np

from gen2smw.emulator import SNES_RATE, render_note
from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.sample import SHORTEST_LOOPED, Sample, looped, whole
from gen2smw.instruments.tuning import tune, tune_one_pitch
from gen2smw.instruments.volume import STEP, last_above, levels
from gen2smw.reading import vgm
from gen2smw.reading.fm_notes import Note, frequency, midi

HELD = 1.0  # seconds to hold a note when recording it
RELEASE = 0.3  # seconds to record after letting go
LONGEST_RECORDED = 0.99  # seconds; longer notes count as this long, because the recording is let go after HELD
SHORTEST_RING_HELD = 0.05  # seconds; hold a note at least this long to hear how it rings

# dB below the peak
LOUD = 20  # still loud enough to need a loop
GONE = 25  # too quiet to hear under the rest of the song
SILENT = 36
RELEASED = 12  # below where the note was let go: it no longer counts as sounding

DRUM_LEVEL = 0.45  # volume of a full-scale drum in the emulator (measured)
DRUM_TOP = 0.8  # highest frequency to keep in a drum / its sample rate


def fm_instrument(notes: list[Note], tuning: float, gain: float, top: float) -> Instrument:
    """Make an instrument for notes with the same patch and attenuation, recorded at their median pitch.

    `tuning` is the song's, `gain` turns the original up or down, and `top` is the highest frequency to keep.
    """
    middle = _middle(notes)
    recorded = replace(middle, patch=replace(middle.patch, vibrato=0))  # AddmusicK adds it
    longest = _longest(notes)
    ring = _ring(recorded, float(np.median(_seconds(notes))))
    speedup = max(note.hz for note in notes) / recorded.hz  # the highest note uses up the sample fastest
    sample, audible_samples = _fm_sample(recorded, longest, (longest + ring) * speedup, gain, top)

    has_one_pitch = _have_one_pitch(notes, tuning)
    if has_one_pitch:
        multiplier, raised = tune_one_pitch(sample.rate)
    else:
        multiplier, raised = _tune_to_notes(notes, tuning, recorded.hz, sample.rate)
    vibrato = middle.vibrato
    if vibrato and longest < 1 / vibrato[0]:
        vibrato = None  # no note is long enough for a full turn
    return Instrument(sample, multiplier, raised, audible_samples, ring, has_one_pitch, vibrato)


def drum_instrument(samples: bytes, rate: float, gain: float, top: float) -> Instrument:
    """Make an instrument for a drum, from its unsigned 8-bit samples.

    The Genesis doesn't smooth them, which is what makes the drums bright.
    """
    positions = (np.arange(int(len(samples) / rate * SNES_RATE)) * rate / SNES_RATE).astype(int)
    wave = (np.frombuffer(samples, np.uint8)[positions] / 128 - 1) * DRUM_LEVEL
    sample = whole(wave, len(wave) / SNES_RATE, gain, min(top, DRUM_TOP * rate))
    multiplier, raised = tune_one_pitch(sample.rate)
    return Instrument(sample, multiplier, raised, _samples_until_gone(levels(wave), sample), has_one_pitch=True)


def fades_out(notes: list[Note]) -> bool:
    """Whether these notes, which share a patch, get too quiet to need a loop."""
    return not _needs_loop(levels(_record(_middle(notes), HELD)), _longest(notes))


def semitone(note: Note, tuning: float) -> int:
    """The nearest MIDI note in the song's tuning."""
    return round(midi(note.hz) - tuning)


def _fm_sample(note: Note, longest: float, sounding: float, gain: float, top: float) -> tuple[Sample, float]:
    """The sample, and how many of its samples it takes to be GONE. It has a loop if it doesn't fade out.

    The notes are up to `longest` seconds long. With their ring, they use up to `sounding` seconds of the sample.
    """
    wave = _record(note, HELD)
    level = levels(wave)
    if _needs_loop(level, longest):
        return looped(wave, note.hz, longest, gain, top), math.inf
    sample = whole(wave, min(last_above(level, SILENT) * STEP, sounding), gain, top)
    return sample, _samples_until_gone(level, sample)


def _have_one_pitch(notes: list[Note], tuning: float) -> bool:
    return len({semitone(note, tuning) for note in notes}) == 1 and all(len(note.pitches) == 1 for note in notes)


def _tune_to_notes(notes: list[Note], tuning: float, recorded_hz: float, rate: float) -> tuple[int, int]:
    """Tune an instrument to notes at several pitches. Returns the same as tune()."""
    uses = Counter(semitone(note, tuning) for note in notes)
    rates = {pitch: rate * (frequency(pitch + tuning) / recorded_hz) for pitch in uses}
    highest = math.ceil(max(midi(hz) for note in notes for _, hz in note.pitches) - tuning)
    return tune(rates, uses, highest)


def _record(note: Note, held: float) -> np.ndarray:
    return render_note(note, held, held + RELEASE)


def _needs_loop(level: np.ndarray, seconds: float) -> bool:
    """Whether notes this long are still loud at the end."""
    return seconds > SHORTEST_LOOPED and level[round(seconds / STEP)] > level.max() - LOUD


def _samples_until_gone(level: np.ndarray, sample: Sample) -> float:
    return (last_above(level, GONE) + 1) * STEP * sample.rate


def _ring(note: Note, held: float) -> float:
    """Seconds until a note that was held this long is RELEASED."""
    held = max(held, SHORTEST_RING_HELD)
    level = levels(_record(note, held))[round(held / STEP) - 1:]
    return float(np.argmax(level < level[0] - RELEASED)) * STEP


def _middle(notes: list[Note]) -> Note:
    """The note with the median pitch."""
    return sorted(notes, key=lambda note: note.hz)[len(notes) // 2]


def _longest(notes: list[Note]) -> float:
    """How long the longest note is held, up to LONGEST_RECORDED."""
    return min(max(_seconds(notes)), LONGEST_RECORDED)


def _seconds(notes: list[Note]) -> list[float]:
    """How long each note is held."""
    return [(note.end - note.start) / vgm.RATE for note in notes]
