"""Play an instrument the way the SNES does, and find out how far that is from what the game plays."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from functools import cache, lru_cache
from itertools import groupby, product

import numpy as np

from gen2smw.emulator import SNES_RATE, render_note
from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.volume import STEP, band_power, levels
from gen2smw.reading.fm_notes import Note, midi
from gen2smw.reading.vgm import RATE

TOO_FAR = (9, 3), (4, 10)  # dB apart, STEPs in a row; what lasts longer is heard sooner
NEAR = 5  # STEPs that a change may come early or late
SWING = 3  # dB; a sound may go up and down this much less than the game's
SETTLED = 5  # STEPs until a note is as loud as it gets
DEPTH = 24  # dB; what is this far below the peak counts as silence
HEARD_BANDS = 30  # dB; a band this far below the loudest one is hidden by it
LISTENING = 2.0  # seconds after a note is let go
MOST_NOTES = 6  # that show how loud an instrument is
LAST_LEVELS = 256  # to remember
MOMENT = 3  # STEPs that the loudest moment of a note lasts
MILLISECOND = RATE / 1000


def furthest_off(instrument: Instrument, notes: list[Note], tuning: float, gain: float) -> float:
    """How much too loud or too quiet any of these notes gets. From 1 on, it's TOO_FAR.

    `tuning` is the song's, and `gain` turns the original up or down.
    """
    return max(_apart(game_levels(note) + 20 * np.log10(gain), our_levels(instrument, note, tuning))
               for note in dict.fromkeys(map(alone, _extremes(notes))))


def too_loud(instrument: Instrument, notes: list[Note], tuning: float, gain: float) -> float:
    """How many dB it's louder than the game on average, in the notes that come most often."""
    ours = game = 0.0
    for note, times in Counter(map(alone, notes)).most_common(MOST_NOTES):
        ours += times * (10 ** (our_levels(instrument, note, tuning) / 10)).sum()
        game += times * (10 ** (game_levels(note) / 10)).sum() * gain ** 2
    return float(10 * np.log10(ours / game))


@cache
def louder_than_game(instrument: Instrument, note: Note, tuning: float) -> tuple[float, float]:
    """How many dB louder a note from `alone` is than in the game: its loudest moment, and all of it."""
    ours, game = our_levels(instrument, note, tuning), game_levels(note)
    moment = np.convolve(10 ** (ours / 10), np.ones(MOMENT)).max() / np.convolve(10 ** (game / 10), np.ones(MOMENT)).max()
    whole = (10 ** (ours / 10)).sum() / (10 ** (game / 10)).sum()
    return 10 * math.log10(moment), 10 * math.log10(whole)


def tone_off(instrument: Instrument, notes: list[Note], tuning: float, gain: float) -> float:
    """How many dB the tone of the usual one of these notes is off on average. Louder parts count more."""
    usual = alone(sorted(notes, key=lambda note: note.end - note.start)[len(notes) // 2])
    seconds = usual.end / RATE
    played = _played(instrument, usual, tuning, round(seconds * SNES_RATE))
    return tone_apart(render_note(usual, seconds, seconds) * gain, played)


def share_off(decibels: float) -> float:
    """The same from 0 to 1, for a sound that is this many dB off."""
    return min(decibels / DEPTH, 1) ** 2


def tone_apart(wave: np.ndarray, other: np.ndarray) -> float:
    """How many dB two sounds are apart on average, over time and in each band. Louder parts count more."""
    steps = round(len(wave) / SNES_RATE / STEP) + 1
    power, other_power = band_power(wave, steps), band_power(other, steps)
    faintest = power.max() * 10 ** (-HEARD_BANDS / 10)
    power, other_power = np.maximum(power, faintest), np.maximum(other_power, faintest)
    weights = np.sqrt(np.maximum(power, other_power))
    return float(np.sqrt(np.average((10 * np.log10(other_power / power)) ** 2, weights=weights)))


def volume_apart(wave: np.ndarray, other: np.ndarray) -> float:
    """How far apart the volumes of two sounds are. Above 1 they clearly are."""
    return _apart(levels(wave), levels(other))


def lacks_tremolo(instrument: Instrument, notes: list[Note], tuning: float) -> bool:
    """Whether you'd miss the chip's tremolo in any of these notes."""
    for note in dict.fromkeys(map(alone, _extremes(notes))):
        if not note.tremolo_hz or note.end / RATE < 1 / note.tremolo_hz + SETTLED * STEP:
            continue
        held = slice(SETTLED, round(note.end / RATE / STEP))
        if _swing(game_levels(note)[held]) - _swing(our_levels(instrument, note, tuning)[held]) > SWING:
            return True
    return False


@cache
def alone(note: Note, exactly: bool = False) -> Note:
    """The note without what makes no difference here, and with rounded times. `exactly` is to the millisecond."""
    if not note.slides_far:
        note = note.where_it_stays()
    step = STEP * RATE
    held = max(round((note.end - note.start) / step), 1)
    heard = held + round(LISTENING / STEP)
    if note.cut < math.inf:
        heard = min(heard, round((note.cut - note.start) / step))
    pitches = tuple((time - note.start, hz) for time, hz in note.pitches)
    end = round(round((note.end - note.start) / MILLISECOND) * MILLISECOND) if exactly else round(held * step)
    lone = replace(note, voice=0, start=0, end=end, pitches=pitches, cut=max(round(heard * step), end),
                   own_vibrato=None, later_vibratos=(), volumes=(), sides=())
    return lone.without("vibrato")  # AddmusicK adds it


@cache
def game_levels(note: Note) -> np.ndarray:
    """The volume in the game of a note from `alone`."""
    return levels(render_note(note, note.end / RATE, note.cut / RATE))


def held_apart(note: Note, other: Note) -> float:
    """How far apart the volumes of two notes are in the game until they're let go. Above 1 they clearly are."""
    held = [game_levels(lone)[:max(round(lone.end / RATE / STEP), 1)] for lone in map(alone, (note, other))]
    return _apart(*held)


@lru_cache(LAST_LEVELS)
def our_levels(instrument: Instrument, note: Note, tuning: float) -> np.ndarray:
    """The volume that the S-DSP plays it at."""
    return levels(_played(instrument, note, tuning, round(note.cut / RATE * SNES_RATE)))


def _played(instrument: Instrument, note: Note, tuning: float, count: int) -> np.ndarray:
    """What the S-DSP makes of a note from `alone`, for so many samples."""
    starts, speeds = zip(*((time, instrument.speed(midi(hz) - tuning)) for time, hz in note.pitches))
    changes = np.array([*starts, max(note.cut, starts[-1] + 1)]) / RATE * SNES_RATE
    places = np.append(0, np.cumsum(np.diff(changes) * speeds))
    wave = instrument.sample.at(np.interp(np.arange(count), changes, places))
    return wave * instrument.envelope(count, instrument.let_go(note) / RATE)


def _swing(level: np.ndarray) -> float:
    """How far a held sound goes up and down in dB, while it swells or fades."""
    steps = np.arange(len(level))
    heard = np.maximum(level, level.max() - DEPTH)
    moves = heard - np.polynomial.Polynomial.fit(steps, heard, 2)(steps)
    return float(moves.std() * 2 * 2 ** 0.5)


def _extremes(notes: list[Note]) -> list[Note]:
    """The notes that can be furthest off, because no other one is both longer and lower, or longer and higher.

    Also the shortest ones with the lowest and highest pitch and of all, and the corners.
    """
    by_pitch = sorted(notes, key=lambda note: note.hz)
    edges = [[note for note in notes if note.hz == edge.hz] for edge in (by_pitch[0], by_pitch[-1])]
    return [*_longer_and_longer(by_pitch), *_longer_and_longer(by_pitch[::-1]),
            *(min(same, key=_length) for same in (*edges, notes)), *_corners(notes)]


def _corners(notes: list[Note]) -> list[Note]:
    """The notes that are the most extreme in length, ring and pitch together, for each way to combine them."""
    sides = np.array([(_length(note), min(note.cut - note.end, LISTENING * RATE), note.hz) for note in notes])
    ranks = np.array([np.unique(side, return_inverse=True)[1] for side in sides.T])
    shares = 2 * ranks / np.maximum(ranks.max(axis=1, keepdims=True), 1) - 1  # from -1 to 1
    return [notes[np.argmax(signs @ shares)] for signs in np.array([*product((-1, 1), repeat=3)])]


def _longer_and_longer(notes: list[Note]) -> list[Note]:
    """The longest note of each pitch, if it's longer than those of all pitches before it."""
    longest: list[Note] = []
    for _, same in groupby(notes, key=lambda note: note.hz):
        note = max(same, key=_length)
        if not longest or _length(note) > _length(longest[-1]):
            longest.append(note)
    return longest


def _length(note: Note) -> int:
    return note.end - note.start


def _apart(wanted: np.ndarray, heard: np.ndarray) -> float:
    """How far apart two volumes are, by themselves or compared with their peaks."""
    peak = max(wanted.max(), heard.max())
    return max(_apart_from(wanted, peak, heard, peak), _apart_from(wanted, wanted.max(), heard, heard.max()))


def _apart_from(wanted: np.ndarray, wanted_peak: float, heard: np.ndarray, peak: float) -> float:
    wanted, heard = np.maximum(wanted - wanted_peak, -DEPTH), np.maximum(heard - peak, -DEPTH)
    return max(_over(wanted, heard), _over(heard, wanted))


def _over(level: np.ndarray, other: np.ndarray) -> float:
    """How much one volume is over the other one, wherever that is NEAR."""
    around = np.concatenate([np.repeat(other[0], NEAR), other, np.repeat(other[-1], NEAR)])
    over = level - _in_a_row(np.maximum, around, 2 * NEAR + 1)
    return max((float(_in_a_row(np.minimum, over, lasts).max()) / apart
                for apart, lasts in TOO_FAR if len(over) >= lasts), default=0.0)


def _in_a_row(pick: np.ufunc, values: np.ndarray, count: int) -> np.ndarray:
    """What np.maximum or np.minimum picks from so many values in a row, from each one on."""
    done = 1
    while done < count:
        more = min(done, count - done)
        values = pick(values[:-more], values[more:])
        done += more
    return values
