"""Trace the chip's pitch in AddmusicK semitones, slides and vibrato."""

from dataclasses import dataclass

from .beat import Beat
from .instruments.record import Bank
from .lengths import Written
from .reading import ym2612 as ym
from .reading.fm import Note
from .reading.vgm import RATE

STILL = 0.05  # semitones, below the threshold of a pitch step
SETTLE = 2  # ticks required by AddmusicK to read a $DD


@dataclass(frozen=True)
class Bend:
    at: int
    key: int
    fraction: int


@dataclass(frozen=True)
class Pitch:
    bends: tuple[Bend, ...]
    vibrato: tuple[int, int] | None  # speed and depth in the driver's units


def pitches(lines: list[list[Written]], bank: Bank, beat: Beat) -> dict[Written, Pitch]:
    return {n: _pitch(n, bank.instruments[n.instrument].tuning, beat) for line in lines for n in line}


def _pitch(note, tuning, beat):
    source = note.part.source
    bends, last = [], None
    for time, hz in note.part.pitches:
        at = beat.ticks(note.start, (time - source.start) / RATE)
        pitch = tuning.pitch(hz)
        if bends and (abs(pitch - last) < STILL or at < bends[-1].at + SETTLE or at + SETTLE > note.ticks):
            continue
        if abs(pitch - round(pitch)) < STILL:
            pitch = round(pitch)
        key, fraction = divmod(round(pitch * 256), 256)
        bends.append(Bend(at, key, fraction))
        last = pitch
    vibrato = None
    if (isinstance(source, Note) and isinstance(source.patch, ym.Patch) and source.lfo & ym.LFO_ON and source.patch.vibrato
            and source.lfo & 7 < len(ym.VIBRATO_SPEEDS)):
        hz = ym.VIBRATO_SPEEDS[source.lfo & 7]
        cents = ym.VIBRATO_DEPTHS[source.patch.vibrato]
        if beat.seconds(note.start, note.sounds) >= 1 / hz:  # less than a turn is not heard as vibrato
            vibrato = round(256 * hz * beat.at(note.start)), round(256 * cents / 100)
    return Pitch(tuple(bends), vibrato)
