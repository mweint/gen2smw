"""Decide pitch ranges from the source before recording each sound once."""

from dataclasses import dataclass, replace

import numpy as np

from gen2smw import emulator
from gen2smw.emulator import SNES_RATE
from gen2smw.reading import ym2612 as ym
from gen2smw.reading.drums import Hit
from gen2smw.reading.song import Song, Part
from gen2smw.reading.vgm import Command, Log, RATE
from . import sample
from .power import GONE, STEP, levels, last_above
from .tuning import Tuning, tune

TONE = 5.3  # dB, audible change across a range
RELEASE = 2  # seconds to hear even a slow FM release
RING_DROP = 8  # dB down from key-off, where a held extension sounds as long as the release
SILENT = 36  # dB down, no audible tail left
ATTACK = 0.1  # seconds, a strike shorter than this has no steady sustain


@dataclass(frozen=True)
class Instrument:
    sample: sample.Sample
    tuning: Tuning
    ring: float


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
            delta = 10 * np.log10((usual[heard] + 1e-12) / (there[heard] + 1e-12))
            if np.sqrt(np.average(delta ** 2, weights=there[heard])) > TONE:
                split = np.sqrt(_hz(edges[0]) * _hz(edges[1]))
                yield from _ranges([n for n in notes if _hz(n) <= split])
                yield from _ranges([n for n in notes if _hz(n) > split])
                return
    yield notes


def _fm(notes):
    """A sustained take with a key-off captures both the sample and its ring."""
    middle = notes[len(notes) // 2]
    hz, note = _hz(middle), middle.source
    longest = max(n.held for n in notes)
    held = max(1.0, longest)  # one second distinguishes a decay from a sustained tone
    writes = [*ym.patch_writes(replace(note.patch, vibrato=0), 0, 0),
              *ym.pitch_writes(note.octave, hz, 0), (ym.KEY, note.patch.started << 4)]
    commands = [Command(0, 0, reg, value) for reg, value in writes]
    commands.append(Command(round(held * RATE), 0, ym.KEY, 0))
    wave = emulator.render(Log(tuple(commands), round((held + RELEASE) * RATE))).mean(1)
    level = levels(wave)
    off = round(held / STEP) - 1
    tail = level[off:]
    # There is no release to time if the envelope has already reached silence.
    ring = 0.0 if tail[0] < level.max() - SILENT else np.argmax(np.r_[tail < tail[0] - RING_DROP, True]) * STEP
    speed = max(p for n in notes for _, p in n.pitches) / hz
    # The S-DSP can advance by just under four samples at each output sample.
    top = min(sample.TOP, (4 * SNES_RATE / speed - 8 * hz) / sample.RATE_RATIO)
    fades = level[off] < level.max() - GONE
    if longest > max(ATTACK, 2 / hz + STEP) and not fades:
        made = sample.make(wave, longest, top, hz)
    else:
        seconds = (last_above(level, SILENT) + 1) * STEP if fades else (longest + ring) * speed
        made = sample.make(wave, seconds, top)
    return made, hz, ring


def _drum(drum):
    """Replay the DAC writes at their logged intervals, including pauses."""
    times = drum.times or np.rint(np.arange(len(drum.samples)) * RATE / drum.rate).astype(int)
    commands = [Command(0, 0, ym.DAC_ON, 0x80)]
    commands.extend(Command(int(time), 0, ym.DAC, value) for time, value in zip(times, drum.samples))
    wave = emulator.render(Log(tuple(commands), round(drum.seconds * RATE))).mean(1)
    # Sample-and-hold images above Nyquist are part of the Genesis drum attack.
    return sample.make(wave, drum.seconds, min(sample.TOP, 0.8 * drum.rate)), 1.0, 0.0


def record(song: Song) -> Bank:
    sounds = {}
    for part in song.parts:
        s = part.source
        key = s.drum if isinstance(s, Hit) else replace(s.patch, vibrato=0)
        sounds.setdefault(key, []).append(part)
    numbers, instruments = {}, []
    for sound, parts in sounds.items():
        for notes in _ranges(parts):
            drum = isinstance(sound, int)
            made, hz, ring = _drum(song.drums[sound]) if drum else _fm(notes)
            tuning = tune(made.rate, hz, [p for n in notes for _, p in n.pitches], drum)
            numbers.update(dict.fromkeys(notes, len(instruments)))
            instruments.append(Instrument(made, tuning, ring))
    return Bank(instruments, numbers)
