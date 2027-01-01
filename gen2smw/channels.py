"""Keep voices on their channels and lend silent channels to other voices."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np

from .emulator import SNES_RATE

from .beat import Beat
from .instruments.record import Bank
from .reading.song import Part

CHANNELS = 8  # S-DSP voices


@dataclass(frozen=True)
class Play:
    part: Part
    start: int
    instrument: int


def assign(beat: Beat, bank: Bank) -> list[list[Play]]:
    voices = {}
    for part, start in beat.starts.items():
        voices.setdefault(part.source.voice, []).append(Play(part, start, bank.numbers[part]))
    if len(voices) <= CHANNELS:
        return [voices[k] for k in sorted(voices)]
    lines = [[] for _ in range(CHANNELS)]
    preferred, active = {}, {}
    plays = sorted((n for line in voices.values() for n in line), key=lambda n: n.start)
    for now, group in groupby(plays, key=lambda n: n.start):
        incoming = {p.part.source.voice: p for p in group}
        active = {v: p for v, p in active.items() if v not in incoming and now < until(p, beat, bank)}
        sounding = active | incoming
        if len(sounding) > CHANNELS:
            loudest = sorted(sounding, key=lambda v: power(sounding[v], now, beat), reverse=True)[:CHANNELS]
            sounding = {v: sounding[v] for v in loudest}
        free = set(range(CHANNELS)) - {preferred[v] for v in active if v in sounding}
        for v in sorted(incoming.keys() & sounding.keys(), key=lambda v: (preferred.get(v) not in free, v)):
            channel = preferred.get(v)
            if channel not in free:
                channel = min(free)
            free.remove(channel)
            lines[channel].append(incoming[v])
            preferred[v] = channel
        active = sounding
    return [line for line in lines if line]


def until(play, beat, bank):
    duration = bank.instruments[play.instrument].duration(play.part.held)
    return play.start + beat.ticks(play.start, duration)


def power(play, now, beat):
    """Compare the sound at the collision, so a dying tail yields to a new attack."""
    first = round(beat.seconds(play.start, now - play.start) * SNES_RATE)
    wave = play.part.audio[first:first + round(beat.frame * SNES_RATE)]
    return np.mean(wave ** 2) if len(wave) else 0.0
