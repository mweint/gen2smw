"""Tell what a listener hears as one note: join notes that run into each other, and leave the chip's own swells to the volume."""

from dataclasses import replace

import numpy as np

from gen2smw import emulator
from gen2smw.instruments.power import GONE, STEP, levels
from . import fm, ym2612 as ym
from .vgm import Log, RATE

WINDOW = 0.05  # seconds, several periods even of a bass
AUDIBLE = 3  # dB, a difference in level that a listener notices
RHYTHM = 0.1  # seconds; what comes faster is a flutter and not a rhythm (London 2002, Music Perception 19, 529)


def _level(wave):
    return 10 * np.log10(np.mean(wave.astype(float) ** 2) + 1e-12)


def join(parts, seam, frame):
    """The chip starts an attack from where the sound before it was. If that still rings, a slow attack isn't heard.

    parts are one voice's. A note isn't joined across the seam, where the loop comes back to.
    """
    size, silent, joined = round(WINDOW * emulator.SNES_RATE), {}, []

    def struck(note):
        """The level of this note's attack after silence."""
        key = note.patch, note.octave, note.pitches[0][1], note.volumes[0][1], note.lfo
        if key not in silent:
            commands = []
            fm.strike(commands, 0, note, note.volumes[0][1])
            silent[key] = _level(emulator.render(Log(tuple(commands), round(WINDOW * RATE))).mean(1))
        return silent[key]

    for part in parts:
        note, before = part.source, joined[-1] if joined else None
        if (before and isinstance(note, fm.Note) and isinstance(note.patch, ym.Patch) and isinstance(before.source, fm.Note)
                and note.patch == before.source.patch and note.start - before.source.end <= frame
                and not (seam is not None and before.start < seam - frame <= part.start) and len(part.audio) >= size):
            held = round(before.held * emulator.SNES_RATE)
            start = _level(part.audio[:size])
            if abs(start - _level(before.audio[max(0, held - size):held])) <= AUDIBLE < start - struck(note):
                b = before.source
                whole = replace(b, end=note.end, pitches=b.pitches + note.pitches, volumes=b.volumes + note.volumes,
                                sides=b.sides + note.sides)
                joined[-1] = replace(before, source=whole, audio=np.concatenate([before.audio, part.audio]))
                continue
        joined.append(part)
    return joined


def steady(parts):
    """The chip can swell a held sound over and over by itself (SSG-EG), while its tone goes its own way.

    Then the swells are changes of volume, like the game's own, and the instrument is what sounds without them.
    """
    swelling = set()
    for part in parts:
        note = part.source
        if isinstance(note, fm.Note) and isinstance(note.patch, ym.Patch) and note.patch.held != note.patch:
            level = levels(part.audio[:round(part.held * emulator.SNES_RATE)])
            loud = np.flatnonzero(np.diff(np.r_[0, level > level.max() - GONE]) > 0)
            if len(loud) > 1 and min(np.diff(loud)) * STEP >= RHYTHM:
                swelling.add(note.patch)
    return [replace(part, source=replace(part.source, patch=part.source.patch.held))
            if getattr(part.source, 'patch', None) in swelling else part for part in parts]
