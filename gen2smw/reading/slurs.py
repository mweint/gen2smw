"""Tell what a listener hears as one note: join notes that run into each other, and part those that the chip strikes again by itself."""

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
    """The chip can swell a held sound over and over by itself (SSG-EG). If it all swells at one speed, each time is a note.

    Otherwise its tone goes its own way. Then the swells are changes of volume, like the game's own, and the instrument is what
    sounds without them.
    """
    swelling = {}
    for part in parts:
        note = part.source
        if isinstance(note, fm.Note) and isinstance(note.patch, ym.Patch) and note.patch.held != note.patch:
            level = levels(part.audio[:round(part.held * emulator.SNES_RATE)])
            loud = np.flatnonzero(np.diff(np.r_[False, level > level.max() - GONE, False])).reshape(-1, 2) * STEP
            loud = loud[np.ptp(loud, axis=1) >= WINDOW]  # a shorter one at the end is no more than the start of an attack
            if len(loud) > 1 and min(np.diff(loud[:, 0])) >= RHYTHM:
                swelling[part] = loud
    held = {part.source.patch for part in swelling if not part.source.patch.pulses}
    for part in parts:
        note = part.source
        if getattr(note, 'patch', None) in held:
            yield replace(part, source=replace(note, patch=note.patch.held))
        elif part in swelling:
            yield from _strikes(part, swelling[part])
        else:
            yield part


def _strikes(part, loud):
    """A note for each time that this one is loud, in seconds from its start."""
    note, times = part.source, np.rint(loud * RATE).astype(int).tolist()
    times[0][0] = 0
    for (on, off), after in zip(times, [*(on for on, _ in times[1:]), None]):
        start, end = note.start + on, min(note.end, note.start + off)
        moves = {name: _during(getattr(note, name), start, end) for name in ('pitches', 'volumes', 'sides')}
        first, last = (time and round(time * emulator.SNES_RATE / RATE) for time in (on, after))
        yield replace(part, source=replace(note, start=start, end=end, **moves), start=part.start + on,
                      audio=part.audio[first:last], since=on)


def _during(path, start, end):
    """What a path of (time, value) does from start to end."""
    before = [value for time, value in path if time <= start]
    return ((start, before[-1]), *((time, value) for time, value in path if start < time < end))
