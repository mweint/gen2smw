"""Put back together the parts of a song whose game plays every note on whichever voice is free.

Such a voice jumps from one part to another all the time, so its notes say nothing about who plays them. Here every
note picks the one that comes after it in its channel, and all of them pick at once, so that the whole song changes
its instruments the least. That is an assignment problem.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from gen2smw.instruments.instrument import Instrument, Played
from gen2smw.reading import vgm
from gen2smw.reading.drums import Hit
from gen2smw.reading.fm_notes import midi
from gen2smw.reading.song import Sound, starts_again
from gen2smw.score.combine import CHANNELS, fades_at

# What it costs to play one note after another. Each semitone between them costs 1.
WIDEST_LEAP = 24
NEW_INSTRUMENT = 100
NEW_VOICE = 8
REST = 4  # for each second
LONGEST_REST = 5  # seconds
NEW_CHANNEL = 4000  # each one that is used
NEVER = 10 ** 6  # the cost of what isn't possible

NEAR = 0.005 * vgm.RATE  # how far a note can go into the next one, which you don't hear


class _Note(NamedTuple):
    sound: Sound
    number: int  # of its instrument
    voice: int
    stops: float  # when you don't hear it anymore, at most until the next note of its voice
    is_cut: bool  # whether it only stops because another one starts right then


def sort_notes(played: Played, instruments: list[Instrument], loop: range | None) -> Played | None:
    """The same notes, in channels that change their instrument the least. None if they don't fit into those."""
    notes = sorted(_notes(played, instruments, loop), key=lambda note: note.sound.start)
    rows, columns = linear_sum_assignment(costs := _costs(notes))
    if costs[rows, columns].max() >= NEVER:
        return None
    before = {after: place for place, after in zip(rows.tolist(), columns.tolist()) if place < len(notes)}
    channels: list[list[_Note]] = []
    channel_of: list[list[_Note]] = []  # for each note
    for place, note in enumerate(notes):
        if place in before:
            channel = channel_of[before[place]]
        else:
            channels.append(channel := [])
        channel.append(note)
        channel_of.append(channel)
    if any(channel[-1].stops > starts_again([note.sound.start for note in channel], loop) + NEAR
           for channel in channels):
        return None
    return {number: [(note.sound, note.number) for note in channel] for number, channel in enumerate(channels)}


def _notes(played: Played, instruments: list[Instrument], loop: range | None) -> Iterator[_Note]:
    for voice, sounds in played.items():
        starts = [sound.start for sound, _ in sounds]
        for (sound, number), after in zip(sounds, [*starts[1:], starts_again(starts, loop)]):
            fades = fades_at(sound, instruments[number])
            is_cut = instruments[number].release is not None and after < fades
            yield _Note(sound, number, voice, min(fades, after), is_cut)


def _costs(notes: list[_Note]) -> np.ndarray:
    """What it costs to go on with each note (column) after each one (row).

    The last rows are the starts of the channels, and the last columns are their ends.
    """
    size = len(notes)
    starts, stops, numbers, voices = (np.array(values) for values in zip(
        *((note.sound.start, note.stops, note.number, note.voice) for note in notes)))
    pitches = np.array([0 if isinstance(note.sound, Hit) else midi(note.sound.hz) for note in notes])
    costs = np.full((size + CHANNELS, size + CHANNELS), float(NEVER))
    costs[size:, :size] = costs[:size, size:] = NEW_CHANNEL / 2
    costs[size:, size:] = 0
    for place, note in enumerate(notes):
        first, last = np.searchsorted(starts, [note.stops - NEAR, note.stops + NEAR])
        later = slice(max(place + 1, int(first)), int(last) if note.is_cut else size)
        if note.is_cut:
            costs[place, size:] = NEVER
        leaps = np.minimum(abs(pitches[later] - pitches[place]), WIDEST_LEAP)
        rests = np.minimum((starts[later] - stops[place]) / vgm.RATE, LONGEST_REST)
        costs[place, later] = (np.where(numbers[later] == numbers[place], leaps, NEW_INSTRUMENT)
                               + NEW_VOICE * (voices[later] != voices[place]) + REST * rests)
    return costs
