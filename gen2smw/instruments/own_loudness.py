"""Find the notes that need a volume of their own, because their instrument isn't as loud as the game there.

Its volume suits most of its notes. But the game can let go of a short one before that is as loud as the others get.
"""

from __future__ import annotations

from itertools import chain

import numpy as np

from gen2smw.instruments.instrument import Instrument, Played
from gen2smw.instruments.listen import alone, louder_than_game
from gen2smw.instruments.square import is_square
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.song import Sound

NOTICED = 1.5  # dB; about what listeners notice in one note of a melody (Friberg & Sundberg)

Louder = dict[tuple[int, Note], float]  # decibels by instrument and note, for those that need it


def find_louder(played: Played, instruments: list[Instrument], tuning: float) -> Louder:
    """How much louder than in the game some notes are, compared with most others of their instrument."""
    by_instrument: dict[int, list[Note]] = {}
    for sound, number in chain(*played.values()):
        if note := _measured(sound):
            by_instrument.setdefault(number, []).append(note)
    louder = {}
    for number, notes in by_instrument.items():
        off = np.array([louder_than_game(instruments[number], note, tuning) for note in notes])
        for note, apart in zip(notes, off - np.median(off, axis=0)):
            if apart.prod() > 0 and abs(apart).min() > NOTICED:  # both its loudest moment and all of it
                louder[number, note] = float(min(apart, key=abs))
    return louder


def louder_by(sound: Sound, number: int, louder: Louder) -> float:
    """How many dB that is for a sound with some instrument."""
    note = louder and _measured(sound)
    return louder.get((number, note), 0.0) if note else 0.0


def _measured(sound: Sound) -> Note | None:
    """The note by itself, if it's an FM note that keeps its volume. The others have the right one already."""
    return alone(sound, exactly=True) if isinstance(sound, Note) and not is_square(sound) and not sound.volumes else None
