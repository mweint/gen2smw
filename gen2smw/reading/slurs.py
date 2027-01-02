"""Make a note of what a listener hears as one: join notes that run into each other, and split one that strikes again."""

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


def split(parts, mix):
    """The chip can take a held sound down and strike it again by itself (SSG-EG). Each time it comes back is a note.

    mix is the level of the whole song at each STEP. What is left of the sound between two strikes lasts until the next
    one, unless the rest of the song covers it.
    """
    for part in parts:
        note, runs = part.source, []
        if isinstance(note, fm.Note) and isinstance(note.patch, ym.Patch) and any(
                note.patch.operators[i][-1] & ym.REPEATS for i in ym.CARRIERS[note.patch.algorithm]):
            level = levels(part.audio[:round(part.held * emulator.SNES_RATE)])
            edges = np.flatnonzero(np.diff(np.r_[False, level > level.max() - GONE, False]))
            over = level - np.resize(mix[round(note.start / RATE / STEP):], len(level))
            for on, off in edges.reshape(-1, 2):
                if runs and np.median(over[runs[-1][1]:on]) > -GONE:
                    runs[-1][1] = on
                runs.append([on, off])
            runs = [(round(on * STEP * RATE), round(off * STEP * RATE)) for on, off in runs]
        if len(runs) < 2 or min(np.diff([on for on, _ in runs])) < RHYTHM * RATE:
            yield part
            continue
        starts = [0, *(on for on, _ in runs[1:])]
        for start, after, (_, off) in zip(starts, [*starts[1:], None], runs):
            begin, end = note.start + start, min(note.end, note.start + off)
            first, last = (None if t is None else round(t * emulator.SNES_RATE / RATE) for t in (start, after))
            yield replace(part, start=part.start + start, audio=part.audio[first:last], source=replace(
                note, start=begin, end=end, since=note.since + start, **{name: _during(getattr(note, name), begin, end)
                                               for name in ('pitches', 'volumes', 'sides')}))


def _during(path, start, end):
    """What a path of (time, value) does from start to end."""
    before = [value for time, value in path if time <= start]
    return ((start, before[-1]), *((time, value) for time, value in path if start < time < end))
