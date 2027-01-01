"""Find the drum hits and their samples."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import NamedTuple

import numpy as np

from gen2smw.reading import ym2612
from gen2smw.reading.mending import HEAD, SILENT_HEAD, UNHEARD_SAMPLES, is_heard, mended
from gen2smw.reading.speeds import Speeds, read_speeds
from gen2smw.reading.square_samples import SquareSamples, read_samples
from gen2smw.reading.vgm import RATE, SAMPLE, UNHEARD, Log, Run
from gen2smw.reading.written import find_hits, leaves_out_repeats
from gen2smw.reading.ym2612 import DRUM_VOICE, Speakers

PIECE = 16  # how many samples to compare at once
LONG_TURN = 0.1 * RATE  # a sample that repeats is a new hit each time if it's at least this long, or else a tone
# The least that's heard between two single notes: dB in their tone (Fritz et al. 2007), cents (Friberg & Sundberg)
TONE_HEARD, TUNING_HEARD = 3.0, 9.0
OCTAVES = 20 * 2 ** np.arange(11)  # Hz; the edges of the bands that a tone is compared in, from the lowest that's heard
FAINT = 1e-3  # of a hit's power; an octave with less than this doesn't count
CENTS, FURTHEST = 4, 25  # how finely a hit's tuning is told, and how many times that it can be off, up or down
# Hz; where two spectra are compared to tell that, up to 8000, with room to move one of them
PITCHES = OCTAVES[0] * 2 ** (np.arange(-FURTHEST, 1200 * np.log2(8000 / OCTAVES[0]) / CENTS + FURTHEST) * CENTS / 1200)
FINE = 1 << 17  # samples of such a spectrum, so that its lowest pitches are a third of a Hz apart

Panning = list[tuple[int, Speakers]]  # when the drums go to other speakers, and which


@dataclass(frozen=True)
class Hit:
    start: int
    end: int  # when the sample ends or the next hit cuts it off
    drum: int  # index into Drums.drums
    speed: float = 1.0  # compared to the drum's fastest hits
    speakers: Speakers = Speakers.BOTH  # at the start
    sides: tuple[tuple[int, Speakers], ...] = ()  # if they change: how long after the start, and the first at 0
    later_speeds: tuple[tuple[int, float], ...] = ()  # when it goes to other ones, and those
    voice: int = DRUM_VOICE

    @property
    def speeds(self) -> tuple[tuple[int, float], ...]:
        return (self.start, self.speed), *self.later_speeds


@dataclass(frozen=True)
class Drum:
    samples: bytes  # unsigned 8-bit
    rate: float  # how fast its fastest hits play them, in Hz, while the game doesn't stop to do something else
    square_voices: int = 0  # how many voices of the square-wave chip play it, or 0 if it's on the FM chip
    repeats: bool = False  # for as long as the hit
    times: tuple[int, ...] = ()  # log steps after its start when a usual hit plays each sample; evenly if it has none

    @property
    def seconds(self) -> float:
        """How long its fastest hits take to play it once."""
        return self.times[-1] / RATE + 1 / self.rate if self.times else len(self.samples) / self.rate


@dataclass(frozen=True)
class Drums:
    hits: tuple[Hit, ...]
    drums: tuple[Drum, ...]
    square: SquareSamples


class _Sound(NamedTuple):
    """What a hit plays."""

    samples: bytes
    repeats: bool


def read(log: Log) -> Drums:
    """Find every hit and the drum it plays."""
    panning = read_panning(log)
    written = _written(log)
    hits = [part for run in sorted([*_stored(log.runs), *written], key=lambda run: run.start)
            for part in _heard_parts(run, panning)]
    fm_hits, fm_drums = _recognized(hits, [*log.runs, *written])
    square = read_samples(log)
    square_hits, square_drums = _recognized(square.hits, square.hits)
    return Drums((*(_in_speakers(hit, panning) for hit in fm_hits),
                  *(replace(hit, drum=hit.drum + len(fm_drums), voice=square.voices[0]) for hit in square_hits)),
                 (*fm_drums, *(replace(drum, square_voices=len(square.voices)) for drum in square_drums)), square)


def _stored(runs: Iterable[Run]) -> list[Run]:
    """The hits among the runs of a log."""
    once = [run for run in runs if not _repeats(run)]
    hits = [*_split(mended(once)), *(turn for run in runs if _repeats(run) for turn in _turns(run))]
    return [run for run in hits if is_heard(run.samples)]


def _repeats(run: Run) -> bool:
    return run.turn is not None and len(run.samples) > run.turn


def _turns(run: Run) -> list[Run]:
    """The hits in a run that repeats."""
    if run.times[run.turn] - run.start < LONG_TURN:
        return [run]
    starts = [*range(0, len(run.samples), run.turn), len(run.samples)]
    return [run.part(first, after) for first, after in pairwise(starts)]


def _recognized(runs: list[Run], logged: list[Run]) -> tuple[list[Hit], list[Drum]]:
    """A hit for each run, and the drums they play. `logged` is what the runs are part of."""
    different, numbers = _different_sounds([_Sound(bytes(run.samples[:run.turn]), run.turn is not None) for run in runs])
    speeds = read_speeds(runs, logged)
    fastest = [max(rate for own, number in zip(speeds, numbers) if number == drum for _, rate in own)
               for drum in range(len(different))]
    hits = []
    for run, number, own in zip(runs, numbers, speeds):
        (_, speed), *later = ((time, rate / fastest[number]) for time, rate in own)
        hits.append(Hit(run.start, run.end, number, speed, later_speeds=tuple(later)))
    return hits, [Drum(sound.samples, rate, repeats=sound.repeats, times=_usual_times(
        sound, rate, [(run, own) for run, number, own in zip(runs, numbers, speeds) if number == drum]))
                  for drum, (sound, rate) in enumerate(zip(different, fastest))]


def _usual_times(sound: _Sound, rate: float, played: list[tuple[Run, Speeds]]) -> tuple[int, ...]:
    """When the most usual hit of a drum plays each sample, in log steps after its start, at the speed of the fastest.

    A game can stop in the middle of a hit to do something else, and the chip holds the last sample until it goes on.
    That makes the drum lower and changes its tone, in every hit a bit differently, so it's the hit that does what most
    do. There are no times if the drum repeats, or if no hit plays it to the end at one speed.
    """
    if sound.repeats:
        return ()
    # A slower hit counts as if it were as fast, because that's how it's played: as the same sound, slowed down.
    hits = [np.round((np.array(run.times) - run.start) * (own[0][1] / rate)).astype(int)
            for run, own in played if len(own) == 1 and sound.samples.startswith(bytes(run.samples))]
    whole = [times for times in hits if len(times) >= len(sound.samples) - UNHEARD_SAMPLES]  # the end isn't heard
    if not whole:
        return ()
    usual = whole[0] if len(whole) == 1 else _most_usual(whole, hits, sound.samples)
    left_out = np.round(np.arange(1, len(sound.samples) - len(usual) + 1) * (RATE / rate)).astype(int)
    return (*usual.tolist(), *(usual[-1] + left_out).tolist())


def _most_usual(whole: list[np.ndarray], hits: list[np.ndarray], samples: bytes) -> np.ndarray:
    """The one of the hits that play a drum to the end that is the least far from what most do.

    That's in its tone and in its tuning, for as long as the usual hit lasts, which is often cut short. Both count in
    the least that's heard. How long a hit takes doesn't tell its tuning: that depends on where the game stops.
    Of the hits that nobody hears a difference between in those, it's the one that the game stops for as long as usual,
    because the stops make a drum rough.
    """
    steps = max(int(min(np.median([times[-1] for times in hits]), *(times[-1] for times in whole))), 1)
    waves = [_held(times, samples, steps) for times in hits if times[-1] >= steps]
    tone = np.median([_tone(wave) for wave in waves], axis=0)
    spectrum = np.mean([_spectrum(wave) for wave in waves], axis=0)[FURTHEST:-FURTHEST]

    def off(times: np.ndarray) -> float:
        wave = _held(times, samples, steps)
        moved = np.lib.stride_tricks.sliding_window_view(_spectrum(wave), len(spectrum))
        cents = CENTS * (int((moved @ spectrum / (np.linalg.norm(moved, axis=1) + 1e-12)).argmax()) - FURTHEST)
        return max(abs(_tone(wave) - tone).max() / TONE_HEARD, abs(cents) / TUNING_HEARD)

    usual = np.median([_stopped(times) for times in hits])
    return min(whole, key=lambda times: (max(off(times), 1), abs(_stopped(times) - usual)))


def _stopped(times: np.ndarray) -> float:
    """The part of a hit that the game stops for."""
    lasts = np.diff(times)
    return float(lasts[lasts > 2 * np.median(lasts)].sum() / lasts.sum())


def _held(times: np.ndarray, samples: bytes, steps: int) -> np.ndarray:
    """What the chip plays in a hit's first log steps, around its middle: it holds each sample until the next."""
    lasts = np.diff(times, append=times[-1] + 1)
    wave = np.repeat(np.frombuffer(samples, np.uint8)[:len(times)].astype(float), lasts)[:steps]
    return wave - wave.mean()


def _tone(wave: np.ndarray) -> np.ndarray:
    """How much of a sound's power is in each octave, in dB."""
    power, hz = abs(np.fft.rfft(wave, 2 * len(wave))) ** 2, np.fft.rfftfreq(2 * len(wave), 1 / RATE)
    octaves = np.array([power[(hz >= low) & (hz < high)].sum() for low, high in pairwise(OCTAVES)])
    return 10 * np.log10(octaves / (octaves.sum() + 1e-12) + FAINT)


def _spectrum(wave: np.ndarray) -> np.ndarray:
    """How strong a sound is at each of PITCHES. The root keeps its strongest ones from being all that counts."""
    size = max(FINE, 2 * len(wave))
    strength = abs(np.fft.rfft(wave * np.hanning(len(wave)), size))
    return np.sqrt(np.interp(PITCHES, np.fft.rfftfreq(size, 1 / RATE), strength))


def _written(log: Log) -> list[Run]:
    """The hits that the file has no samples for. A few samples around a stored drum are only its edges."""
    times, values, are_on = [], [], False
    for time, port, register, value in log.commands:
        if (port, register) == (0, ym2612.DAC_ON):
            are_on = bool(value & 0x80)
        elif (port, register) == (0, ym2612.DAC) and are_on:
            times.append(time)
            values.append(value)
    stored = np.array([-RATE, *(time for time, port, _, _ in log.commands if port == SAMPLE), log.length + RATE])
    after = np.searchsorted(stored, times)
    is_apart = np.minimum(times - stored[after - 1], stored[after] - times) > UNHEARD
    times, values = np.array(times, int)[is_apart], np.array(values, int)[is_apart]
    return find_hits(times, values, leaves_out_repeats(values))


def _split(runs: list[Run]) -> list[Run]:
    """Split runs that hold more than one hit."""
    heads = {bytes(run.samples[:HEAD]) for run in runs}
    heads = {head for head in heads if max(head) - min(head) >= SILENT_HEAD}
    return [run.part(first, after)
            for run in runs for first, after in pairwise([*_hit_starts(bytes(run.samples), heads), len(run.samples)])]


def _hit_starts(samples: bytes, heads: set[bytes]) -> list[int]:
    """Where a drum starts in a run's samples."""
    starts = [0]
    for position in range(HEAD, len(samples)):
        if position - starts[-1] >= HEAD and samples[position:position + HEAD] in heads:
            starts.append(position)
    return starts


def _different_sounds(sounds: list[_Sound]) -> tuple[list[_Sound], list[int]]:
    """Those that differ, and the number of the one that each sound is.

    Logs often hold several copies of a drum: cut short, starting late, or with samples missing.
    Those count as the same drum.
    """
    different: list[_Sound] = []
    numbers: dict[_Sound, int] = {}
    for sound in sorted(dict.fromkeys(sounds), key=lambda sound: len(sound.samples), reverse=True):
        number = next((number for number, known in enumerate(different) if sound.repeats == known.repeats
                       and not sound.repeats and _is_copy(sound.samples, known.samples)), len(different))
        if number == len(different):
            different.append(sound)
        numbers[sound] = number
    return different, [numbers[sound] for sound in sounds]


def _is_copy(samples: bytes, known: bytes) -> bool:
    """Whether nearly all of a drum is at about the same place in a known one, going by every other piece."""
    starts = range(0, max(len(samples) - 2 * PIECE, 1), 2 * PIECE)
    found = 0
    for start in starts:
        piece = samples[start:start + PIECE]
        if known.find(piece, max(start - UNHEARD_SAMPLES, 0), start + PIECE + UNHEARD_SAMPLES) >= 0:
            found += 1
    return found > 0.9 * len(starts)


def read_panning(log: Log) -> Panning:
    """They're in both speakers at first."""
    port, place = divmod(ym2612.DRUM_VOICE, 3)
    return [(-1, Speakers.BOTH), *((time, ym2612.read_speakers(value)) for time, at, register, value in log.commands
                                   if (at, register) == (port, ym2612.PANNING + place))]


def _sides(start: int, end: int, panning: Panning) -> Panning:
    """The speakers that a hit is in: at the start, and what they change to if you can hear that."""
    first, last = (bisect_right(panning, time, key=lambda change: change[0]) - 1
                   for time in (start + UNHEARD, end - UNHEARD))
    sides = [(start, panning[first][1])]
    for (time, speakers), (until, _) in pairwise([*panning[first + 1:last + 1], (end, None)]):
        if until - time > UNHEARD and speakers != sides[-1][1]:
            sides.append((time, speakers))
    return sides


def _heard_parts(run: Run, panning: Panning) -> Iterator[Run]:
    """The parts of a hit that are in any speaker."""
    sides = _sides(run.start, run.end, panning)
    if all(speakers for _, speakers in sides):
        yield run
        return
    for (is_on, start), (_, end) in pairwise([*_switches(sides), (False, run.end + 1)]):
        if is_on:
            yield run.part(bisect_left(run.times, start), bisect_left(run.times, end))


def _switches(sides: Panning) -> Iterator[tuple[bool, int]]:
    """When a hit starts or stops to be in any speaker."""
    before = None
    for time, speakers in sides:
        if bool(speakers) != before:
            before = bool(speakers)
            yield before, time


def _in_speakers(hit: Hit, panning: Panning) -> Hit:
    sides = _sides(hit.start, hit.end, panning)
    changes = tuple((time - hit.start, speakers) for time, speakers in sides) if len(sides) > 1 else ()
    return replace(hit, speakers=sides[0][1], sides=changes)
