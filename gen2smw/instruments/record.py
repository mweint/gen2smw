"""Decide pitch ranges from the source before recording each sound once."""

from dataclasses import dataclass, replace

import numpy as np

from gen2smw import emulator
from gen2smw.emulator import SNES_RATE
from gen2smw.reading import sn76489 as sn, ym2612 as ym
from gen2smw.reading.drums import Hit
from gen2smw.reading.song import Song, Part
from gen2smw.reading.vgm import Command, Log, RATE, SQUARE
from . import sample
from .power import GONE, STEP, levels, last_above
from .tuning import Tuning, tune

RELEASE = 2  # seconds to hear even a slow FM release
RELEASED = 8  # dB down, where a held extension sounds as long as the release
SILENT = 36  # dB down, no audible tail left
ATTACK = 0.1  # seconds of the attack used to compare timbre


@dataclass(frozen=True)
class Instrument:
    sample: sample.Sample
    tuning: Tuning
    ring: float
    stop: float = np.inf

    def duration(self, held):
        """A patch that went silent before key-off has no release."""
        return self.stop if held >= self.stop else held + self.ring


@dataclass(frozen=True)
class Bank:
    instruments: list[Instrument]
    numbers: dict[Part, int]


def _hz(part):
    return part.pitches[0][1]


def _tone(part, seconds):
    """Power in octaves relative to the fundamental, independent of note volume."""
    audio = part.audio[:round(seconds * SNES_RATE)]
    power = abs(np.fft.rfft(audio * np.hanning(len(audio)))) ** 2
    hz = np.fft.rfftfreq(len(audio), 1 / SNES_RATE)
    edges = _hz(part) * 2.0 ** (np.arange(-1, 10) - 0.5)
    bands = np.histogram(hz, edges, weights=power)[0]
    return bands / max(bands.sum(), np.finfo(float).eps)


def _ranges(notes):
    """Divide only where shifting the middle pitch would change the ends' timbre."""
    if isinstance(notes[0].source, Hit):
        yield notes
        return
    notes = sorted(notes, key=_hz)
    middle = notes[len(notes) // 2]
    edges = notes[0], notes[-1]
    seconds = min(ATTACK, *(min(n.held, len(n.audio) / SNES_RATE) for n in (*edges, middle)))
    if _hz(edges[0]) != _hz(edges[1]) and seconds >= STEP:
        usual = _tone(middle, seconds)
        for end in edges:
            there = _tone(end, seconds)
            heard = there > there.max() * 10 ** (-GONE / 10)
            if not heard.any():
                continue
            delta = 10 * np.log10((usual[heard] + 1e-12) / (there[heard] + 1e-12))
            if np.sqrt(np.average(delta ** 2, weights=there[heard])) > sample.TONE:
                split = np.sqrt(_hz(edges[0]) * _hz(edges[1]))
                yield from _ranges([n for n in notes if _hz(n) <= split])
                yield from _ranges([n for n in notes if _hz(n) > split])
                return
    yield notes


def _ring(level, held):
    """Duration of the audible extension, measured from the actual key-off."""
    tail = level[max(0, round(held / STEP) - 1):]
    if not len(tail) or tail[0] < level.max() - SILENT:
        return 0.0
    return np.argmax(np.r_[tail < tail[0] - RELEASED, True]) * STEP


def _strike(commands, time, note, attenuation):
    writes = [*ym.patch_writes(replace(note.patch, vibrato=0), attenuation, 0),
              *ym.pitch_writes(note.octave, note.pitches[0][1], 0), (ym.KEY, note.patch.started << 4)]
    commands.extend(Command(time, 0, reg, value) for reg, value in writes)


def _take(part, before, held, attenuation):
    """Key-on resumes from the level the preceding key left in the operators."""
    commands, start = [], 0
    if before is not None and not isinstance(before, Hit):
        start = part.source.start - before.start
        _strike(commands, 0, before, before.volumes[0][1])
        commands.append(Command(min(start, before.end - before.start), 0, ym.KEY, 0))
    _strike(commands, start, part.source, attenuation)
    commands.append(Command(start + round(held * RATE), 0, ym.KEY, 0))
    log = Log(tuple(commands), start + round((held + RELEASE) * RATE))
    return emulator.render(log).mean(1)[round(start * SNES_RATE / RATE):]


def _fm(notes, previous):
    """A typical attack and key-off describe the patch even when one note is very long."""
    hz = _hz(notes[len(notes) // 2])
    longest = max(n.held for n in notes)
    usual = np.median([n.held for n in notes])
    middle = min((n for n in notes if _hz(n) == hz), key=lambda n: abs(n.held - usual))
    speed = max(p for n in notes for _, p in n.pitches) / hz
    # The S-DSP can advance by just under four samples at each output sample.
    top = min(sample.TOP, (4 * SNES_RATE / speed - 8 * hz) / sample.RATE_RATIO)
    # Summed carriers can clip in the YM mixer at full level.
    attenuation = round(np.median([n.source.volumes[0][1] for n in notes]))
    wave = _take(middle, previous[middle], longest, attenuation)
    level = levels(wave[:round(longest * SNES_RATE)])
    # Only keys released while the patch is still audible can have a ring.
    # Let the usual one go in isolation, with no next attack to cut it off.
    last = last_above(level, GONE)
    held = [n.held for n in notes if round(n.held / STEP) <= last + 1]
    ring = 0.0
    if held:
        release = float(np.median(held))
        take = wave if release == longest else _take(middle, previous[middle], release, attenuation)
        # Some patches never fade. Nobody hears more than the longest gap before a next attack.
        gap = max(len(n.audio) / SNES_RATE - n.held for n in notes)
        ring = min(_ring(levels(take), release), max(0.0, gap))
    repeating = any(op and op[-1] & ym.REPEATS for op in middle.source.patch.operators)
    silent = last_above(level, SILENT) + 1
    stop = silent * STEP if silent < len(level) else np.inf
    made = sample.make(wave, min(longest, stop), top, hz, repeating, ring if longest < stop else 0)
    return made, hz, ring, stop


def _sustain(notes, frame):
    """Choose the S-DSP slope nearest the usual fall per second, independent of note level."""
    slopes = []
    for n in notes:
        times, steps = np.array(n.source.volumes).T
        at = np.arange(n.source.start, n.source.end, frame)
        if len(at) > 1:
            level = np.array(sn.VOLUMES)[steps[np.searchsorted(times, at, 'right') - 1]]
            time = (at - at.mean()) / RATE
            slopes.append(time @ (20 * np.log10(level)) / (time @ time))
    return int(abs(sample.SLOPES - np.median(slopes)).argmin()) if slopes else 0


def _square(notes, frame):
    middle = notes[len(notes) // 2]
    hz, kind = _hz(middle), middle.source.patch
    speed = max(p for n in notes for _, p in n.pitches) / hz
    # Noise has no audible turn. Half a second gives independent attacks and a stationary spectrum.
    period = 0.5 if kind == sn.Waveform.NOISE else 1 / hz
    writes = tuple(Command(0, SQUARE, r, v) for r, v in sn.sound_writes(kind, hz))
    wave = emulator.render(Log(writes, round((period + 2 * ATTACK) * RATE))).mean(1)
    top = min(sample.TOP, 4 * SNES_RATE / speed / sample.RATE_RATIO)
    made = sample.periodic(wave[round(ATTACK * SNES_RATE):], period, top, _sustain(notes, frame))
    return made, hz, 0.0


def _drum(drum):
    """Replay the DAC writes at their logged intervals, including pauses."""
    times = drum.times or np.rint(np.arange(len(drum.samples), dtype=float) * RATE / drum.rate).astype(np.int64)
    commands = [Command(0, 0, ym.DAC_ON, 0x80)]
    turns = 3 if drum.repeats else 1  # the middle turn has a neighbour on both sides
    for turn in range(turns):
        start = round(turn * drum.seconds * RATE)
        commands.extend(Command(start + int(time), 0, ym.DAC, value) for time, value in zip(times, drum.samples))
    wave = emulator.render(Log(tuple(commands), round(turns * drum.seconds * RATE))).mean(1)
    if drum.repeats:
        return sample.periodic(wave[round(drum.seconds * SNES_RATE):], drum.seconds, drum.rate / sample.RATE_RATIO), 1.0, 0.0
    # Sample-and-hold images above Nyquist are part of the Genesis drum attack.
    return sample.make(wave, drum.seconds, min(sample.TOP, 0.8 * drum.rate)), 1.0, 0.0


def record(song: Song) -> Bank:
    sounds, previous, last = {}, {}, {}
    for part in song.parts:
        s = part.source
        previous[part] = last.get(s.voice)
        last[s.voice] = s
        key = s.drum if isinstance(s, Hit) else s.patch
        if isinstance(key, ym.Patch):
            key = replace(key, vibrato=0, tremolo=0)
        sounds.setdefault(key, []).append(part)
    numbers, instruments = {}, []
    for sound, parts in sounds.items():
        for notes in _ranges(parts):
            drum = isinstance(sound, int)
            stop = np.inf
            if drum:
                made, hz, ring = _drum(song.drums[sound])
            elif isinstance(sound, sn.Waveform):
                made, hz, ring = _square(notes, song.frame)
            else:
                made, hz, ring, stop = _fm(notes, previous)
            tuning = tune(made.rate, hz, [p for n in notes for _, p in n.pitches], drum)
            numbers.update(dict.fromkeys(notes, len(instruments)))
            instruments.append(Instrument(made, tuning, ring, stop))
    return Bank(instruments, numbers)
