"""Decide pitch ranges from the source before recording each sound once."""

from collections import Counter
from dataclasses import dataclass, replace
from statistics import median_high

import numpy as np

from gen2smw import emulator, progress
from gen2smw.emulator import SNES_RATE
from gen2smw.reading import fm, sn76489 as sn, ym2612 as ym
from gen2smw.reading.drums import Hit
from gen2smw.reading.song import Song, Part
from gen2smw.reading.vgm import Command, Log, RATE, SQUARE
from . import sample
from .power import GONE, SIZE, STEP, band_power, levels, last_above
from .tuning import Tuning, tune

RELEASED = 8  # dB down, where a held extension sounds as long as the release
SILENT = 36  # dB down, no audible tail left
ATTACK = 0.1  # seconds of the attack used to compare timbre
HALF = 10  # dB down, half as loud to a listener (Stevens 1955, J. Acoust. Soc. Am. 27, 815)
WINDOW = 0.05  # seconds, integrate several periods even at bass pitches


@dataclass(frozen=True)
class Instrument:
    sample: sample.Sample
    tuning: Tuning
    release: int = 0  # S-DSP rate of the fade after key-off, or 0 where the note is held on through a short ring


@dataclass(frozen=True)
class Bank:
    instruments: list[Instrument]
    numbers: dict[Part, int]
    lasts: dict[Part, float]  # seconds that each note sounds


def _hz(part):
    return part.pitches[0][1]


def _top(notes, hz):
    """A recording at this pitch may hold nothing that the highest note, bends included, would play above Nyquist."""
    return SNES_RATE / 2 * hz / max(p for n in notes for _, p in n.pitches)


def _limit(wave, top):
    size = 2 * len(wave)  # with silence after it, or the end would run into the start
    spectrum = np.fft.rfft(wave, size)
    spectrum[np.fft.rfftfreq(size, 1 / SNES_RATE) >= top] = 0
    return np.fft.irfft(spectrum, size)[:len(wave)]


def _tone(part, seconds, notes):
    """Power in octaves relative to the fundamental that a recording of this note for these notes keeps."""
    top = min(_top(notes, _hz(part)), sample.KNEE * sample.RATE_RATIO * sample.TOP)
    audio = part.audio[:round(seconds * SNES_RATE)]
    power = abs(np.fft.rfft(audio * np.hanning(len(audio)))) ** 2
    hz = np.fft.rfftfreq(len(audio), 1 / SNES_RATE)
    power[hz >= top] = 0
    edges = _hz(part) * 2.0 ** (np.arange(-1, 10) - 0.5)
    bands = np.histogram(hz, edges, weights=power)[0]
    return bands / max(bands.sum(), np.finfo(float).eps)


def _difference(note, other, notes):
    """How far a recording of one note for these notes is from the other's own in tone, in dB."""
    turn = _turn(other)
    if turn:
        return _through(note, other, notes, turn)
    seconds = min(ATTACK, *(min(n.held, len(n.audio) / SNES_RATE) for n in (note, other)))
    if seconds < STEP:
        return 0
    there = _tone(other, seconds, [other])
    heard = there > there.max() * 10 ** (-GONE / 10)
    if not heard.any():
        return 0
    delta = 10 * np.log10((_tone(note, seconds, notes)[heard] + 1e-12) / there[heard])
    return np.sqrt(np.average(delta ** 2, weights=there[heard]))


def _through(note, other, notes, turn):
    """The same for a tone that keeps turning, at each moment of its first turn: a recording turns slower on a lower note."""
    speed = _hz(other) / _hz(note)
    steps = int(min(turn, len(note.audio) / SNES_RATE / speed) / STEP)
    size = steps * SIZE
    audio = _limit(note.audio[:round(size * speed)], min(_top(notes, _hz(note)), sample.KNEE * sample.RATE_RATIO * sample.TOP))
    played = np.fft.irfft(np.fft.rfft(audio), size) * size / len(audio)
    there = band_power(other.audio[:size].astype(float), steps)
    power = there.sum(axis=0)
    return sample.apart(sample.colours(there), sample.colours(band_power(played, steps)), power > power.max() * 10 ** (-GONE / 10))


def _repeats(note):
    """Whether the chip moves the tone over and over by itself."""
    patch = getattr(note.source, 'patch', None)
    return isinstance(patch, ym.Patch) and any(op and op[-1] & (ym.REPEATS | ym.HOLDS) == ym.REPEATS for op in patch.operators)


def _turn(note):
    """Seconds until the tone is back where it started, or 0 if it doesn't move by itself."""
    steps = round(min(note.held, len(note.audio) / SNES_RATE) / STEP)
    return (_repeats(note) and steps and sample.turn(band_power(note.audio, steps))) or 0


def _struck(notes):
    """Without the notes whose attack the chip swallowed, as it can when one interrupts the note before it.

    They are far softer than others of the same pitch.
    """
    size, pitches = round(ATTACK * SNES_RATE), {}
    for n in notes:
        level = 10 * np.log10(np.mean(n.audio[:size].astype(float) ** 2) + 1e-12)
        pitches.setdefault(_hz(n), []).append((level + ym.ATTENUATION_STEP * n.source.volumes[0][1], n))
    usual = {hz: median_high([level for level, _ in same]) for hz, same in pitches.items()}
    return [n for hz, same in pitches.items() for level, n in same if level > usual[hz] - HALF]


def _ranges(notes):
    """The notes that one recording serves, and the pitch whose recording plays all of them with the closest timbre.

    With it come all pitches whose recordings have the timbre of all of them. The notes are divided only where there's none.
    """
    usual = _struck(notes) if isinstance(getattr(notes[0].source, 'patch', None), ym.Patch) else notes
    pitches = {_hz(n): n for n in sorted(usual, key=lambda n: (_hz(n), n.held))}  # the longest note of each
    # The swells that the chip repeats are in the volume, so hear these without them.
    pitches = {hz: replace(n, audio=_take(n, None, n.held, n.source.volumes[0][1], 0)) if _repeats(n) else n for hz, n in pitches.items()}
    hz = min(pitches)
    alike = [hz]
    if not isinstance(notes[0].source, Hit) and len(pitches) > 1:
        errors = {hz: max(_difference(note, other, notes) for other in pitches.values()) for hz, note in pitches.items()}
        hz = min(errors, key=errors.get)
        if errors[hz] > sample.TONE:
            split = np.sqrt(min(pitches) * max(pitches))
            yield from _ranges([n for n in notes if _hz(n) <= split])
            yield from _ranges([n for n in notes if _hz(n) > split])
            return
        alike = [hz for hz, error in errors.items() if error <= sample.TONE]
    yield notes, hz, alike


def _lasts(part):
    """A note sounds until it ends by itself, or until it has faded after its key-off or the next attack cuts it."""
    level = levels(part.audio)
    off = max(0, round(part.held / STEP) - 1)
    silent = last_above(level[:off + 1], SILENT) + 1
    if silent <= off:
        return silent * STEP
    tail = level[off:]
    end = off + np.argmax(np.r_[tail < tail[0] - RELEASED, True]) if len(tail) else 0
    return max(part.held, min(end * STEP, len(part.audio) / SNES_RATE))


def _release(notes, lasts, made):
    """An FM operator's release falls by as many dB each second, as the chip's exponential decrease does.

    A ring that is held on instead stays at one level until it should be RELEASED dB down. That isn't heard while it's more
    than LEVEL off for no longer than the WINDOW in which changes of volume are followed.
    """
    again = [n for n in notes if n.since]
    if again:  # the sound goes on quietly until the chip strikes it again, so fade until then from where the envelope is
        gap = np.median([len(n.audio) / SNES_RATE - n.held for n in again])
        level = 2047 * made.envelope(np.median([n.held for n in again]))
        return int(np.flatnonzero(sample.PERIODS >= gap * SNES_RATE / np.sum(sample.ENVELOPE < level))[-1])
    rings = [lasts[n] - n.held for n in notes]
    whole = [ring for n, ring in zip(notes, rings) if ring > 0 and n.held + ring < len(n.audio) / SNES_RATE - STEP]
    if not whole or np.median(whole) * (1 - sample.LEVEL / RELEASED) <= WINDOW:
        return 0
    return 1 + int(abs(np.log(sample.SLOPES[1:] * -np.median(whole) / RELEASED)).argmin())


def _take(part, before, held, attenuation, ring):
    """Key-on resumes from the level the preceding key left in the operators."""
    commands, start = [], 0
    if before is not None and not isinstance(before, Hit):
        start = part.source.start - before.start
        fm.strike(commands, 0, before, before.volumes[0][1])
        commands.append(Command(min(start, before.end - before.start), 0, ym.KEY, 0))
    fm.strike(commands, start, part.source, attenuation)
    commands.append(Command(start + round(held * RATE), 0, ym.KEY, 0))
    log = Log(tuple(commands), start + round((held + ring) * RATE))
    return emulator.render(log).mean(1)[round(start * SNES_RATE / RATE):]


def _typical(notes, hz):
    """The notes that one recording serves, with a typical one of them at this pitch to record.

    Something in a sound may ring only after the key-on, and not when the chip strikes it again. Then it's the note that is closest
    to all, or one of each kind where either is heard to be further off than it would be from its own.
    """
    usual = np.median([n.held for n in notes])
    there = sorted((n for n in _struck(notes) if _hz(n) == hz), key=lambda n: abs(n.held - usual))
    if len({n.since > 0 for n in notes}) == 1:
        return [(notes, there[0])]
    there = [n for n in there if n.held >= usual]
    counts, sounds = Counter((_hz(n), n.since) for n in notes), {(_hz(n), n.since): n for n in notes}
    offs = np.array([[_through(n, sounds[sound], notes, sounds[sound].held) for n in there] for sound in counts])
    weights, again = np.array(list(counts.values())), np.array([since > 0 for _, since in counts])
    best = (weights @ offs).argmin()
    kinds = np.array([np.average(offs[kind], axis=0, weights=weights[kind]) for kind in (~again, again)])
    if (kinds[:, best] - kinds.min(axis=1)).max() <= sample.TONE:
        return [(notes, there[best])]
    return [([n for n in notes if (n.since > 0) == kind], there[i]) for kind, i in enumerate(kinds.argmin(axis=1))]


def _fm(notes, middle, previous, lasts):
    """A typical attack and key-off describe the patch even when one note is very long."""
    longest, hz = max(n.held for n in notes), _hz(middle)
    # Summed carriers can clip in the YM mixer at full level.
    attenuation = round(np.median([n.source.volumes[0][1] for n in notes]))
    ring = max(0, max(lasts[n] for n in notes) - longest)
    top = _top(notes, hz)
    wave = _limit(middle.audio if middle.since else _take(middle, previous[middle], longest, attenuation, ring), top)
    level = levels(wave[:round(longest * SNES_RATE)])
    repeating = any(op and op[-1] & ym.REPEATS for op in middle.source.patch.operators)
    silent = last_above(level, SILENT) + 1
    stop = silent * STEP if silent < len(level) else np.inf
    source = middle.source
    wobble = 1 / ym.LFO_SPEEDS[source.lfo & 7] if source.patch.wobbles(source.lfo)[1] else None
    audible = max(last_above(levels(n.audio)[:max(1, round(n.held / STEP))], GONE) + 1 for n in notes) * STEP
    return sample.make(wave, min(longest, stop), min(sample.TOP, top), hz, repeating,
                       ring if longest < stop else 0, wobble, audible)


def _fade(notes, frame):
    """The chip's envelope that's nearest to how the game moves the volume inside these notes, independent of their level."""
    falls = []
    for n in notes:
        times, steps = np.array(n.source.volumes).T
        at = np.arange(n.source.start, n.source.end, frame)
        level = 20 * np.log10(np.array(sn.VOLUMES)[steps[np.searchsorted(times, at, 'right') - 1]])
        falls.append(level - level[0])
    counts = np.array([sum(len(fall) > i for fall in falls) for i in range(max(map(len, falls)))])
    usual = np.array([sum(fall[i] for fall in falls if len(fall) > i) for i in range(len(counts))]) / counts
    return sample.nearest((np.arange(len(counts)) + 0.5) * frame / RATE, usual, counts)


def _square(notes, hz, frame):
    kind = notes[0].source.patch
    # Noise has no audible turn. Half a second gives independent attacks and a stationary spectrum.
    period = 0.5 if kind == sn.Waveform.NOISE else 1 / hz
    writes = tuple(Command(0, SQUARE, r, v) for r, v in sn.sound_writes(kind, hz))
    wave = emulator.render(Log(writes, round((period + 2 * ATTACK) * RATE))).mean(1)
    top = _top(notes, hz)
    wave = _limit(wave, top)[round(ATTACK * SNES_RATE):]
    return sample.periodic(wave, period, min(sample.TOP, top), *_fade(notes, frame))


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
        return sample.periodic(wave[round(drum.seconds * SNES_RATE):], drum.seconds, drum.rate / sample.RATE_RATIO)
    # Sample-and-hold images above Nyquist are part of the Genesis drum attack.
    return sample.make(wave, drum.seconds, min(sample.TOP, 0.8 * drum.rate))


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
    lasts = {p: _lasts(p) for p in song.parts}
    numbers, instruments = {}, []
    left = [progress.making(max(p.held for p in parts)) if isinstance(sound, ym.Patch) else 0
            for sound, parts in sounds.items()]
    for i, (sound, parts) in enumerate(sounds.items()):
        progress.report(sum(left[i:]), "Making instrument %d of %d", i + 1, len(sounds))
        for whole, hz, alike in _ranges(parts):
            for notes, middle in _typical(whole, hz) if isinstance(sound, ym.Patch) else [(whole, None)]:
                drum = isinstance(sound, int)
                if drum:
                    made, hz = _drum(song.drums[sound]), 1.0
                elif isinstance(sound, sn.Waveform):
                    made = _square(notes, hz, song.frame)
                else:
                    made = _fm(notes, middle, previous, lasts)
                    if made.loop is None:
                        # The higher a note, the sooner this ends. Record it high enough to last until each of them is let go.
                        lowest = max(min(lasts[n], n.held) * _hz(n) for n in notes) * made.rate / len(made.wave)
                        if lowest > hz:
                            hz = min((p for p in alike if p >= lowest), default=max(alike))
                            made = _fm(notes, _typical(notes, hz)[0][1], previous, lasts)
                tuning = tune(made.rate, hz, [p for n in notes for _, p in n.pitches], drum)
                numbers.update(dict.fromkeys(notes, len(instruments)))
                release = 0 if drum or made.loop is None else _release(whole, lasts, made)
                instruments.append(Instrument(made, tuning, release))
    return Bank(instruments, numbers, lasts)
