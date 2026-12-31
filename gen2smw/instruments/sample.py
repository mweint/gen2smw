"""Turn a recorded instrument into a SNES sample, looped if it has to sustain."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import cache
from itertools import product

import numpy as np
import scipy.signal as ss

from gen2smw.emulator import SNES_RATE
from gen2smw.instruments import interpolation
from gen2smw.instruments.brr import BLOCK, PEAK, Brr
from gen2smw.instruments.envelope import FASTEST, INSTANT, NO_FALL, RATE_STEPS, Envelope, curves, times_in
from gen2smw.instruments.remembered import remembered
from gen2smw.instruments.volume import GONE, STEP, band_power, levels

RATE_RATIO = 2.5  # sample rate / highest frequency kept
LEAST_RATE_RATIO = 2.3  # for a loop, which has a round number of samples
CUTOFF = 0.47  # of the sample rate, which can't hold anything above half of it
DULLEST = 3200  # Hz; always keep at least this much, if that's possible
POWER_KEPT = 1 - 1e-4  # the share below the highest frequency that matters
FADE_OUT = 0.005  # seconds
UPSAMPLING = 8
LAST_WAVES = 64  # to remember
FILTERED = 3200  # samples of the recording that can still change the ones before them
SONG_VOLUME = 255  # AddmusicK's w
HIGHEST_VOLUME = 255  # AddmusicK's v
LOUDEST = 327  # as if v went on: $FA$03 makes a sound louder than that, up to the most that the S-DSP can do
VELOCITY = 0xFC  # what AddmusicK makes of a q that ends in f, as all of ours do
PAN_CENTER, PAN_SIDE = 0x51, 0x7F  # from AddmusicK's pan table: the middle, and a speaker that gets everything
SUSTAIN_STEPS = RATE_STEPS[:20]  # faster ones are no use here
# All ways to fade a loop: at one speed, or down to some level at one and then on at another
SUSTAIN_RATES = range(len(SUSTAIN_STEPS))
FADES = [*(Envelope(sustain_rate=rate) for rate in SUSTAIN_RATES),
         *(Envelope(INSTANT, *numbers) for numbers in product(range(FASTEST + 1), range(NO_FALL), SUSTAIN_RATES))]
NO_FADE = Envelope()
HARDLY_CLOSER = 0.1  # dB on average; one speed is as good as two if those are no closer than this
TURN_SAMPLES = 4096  # how finely to measure one turn of a wave
HIGHEST = 22000  # Hz; the SNES plays what is above 16000 as something lower, but this only gets down to 10000
FAINTEST_PEAK = 1000  # a quieter sample would be badly rounded
PHASES = np.radians(np.arange(0, 180, 5))  # to try; half a turn only turns a wave upside down
LOOP_STARTS = np.arange(0.05, 0.27, 0.02)  # seconds
SHORTEST_LOOPED = 0.1  # seconds; shorter notes don't get a loop
LOOP_CYCLES = 2  # a loop is this long, and starts no earlier than that, to crossfade
AFTER_LOOP_START = 0.03  # seconds of the longest note that have to be left where the loop starts
SETTLED = 0.99  # seconds; later on, notes hardly change their tone, only their volume
LEAST_COMPARED = 0.15  # seconds of a loop
LOOP_SLACK = 1  # dB a loop may be worse than the best one, if it starts earlier


@dataclass(frozen=True)
class Loop:
    """What a loop repeats."""

    start: float | None = None  # seconds; the best one if it isn't given
    averages: bool = False  # hold the average tone from then on, and not the one it starts with


class TooLoudError(ValueError):
    """The SNES can't play a sound this loud."""

    def __init__(self, times: float) -> None:
        super().__init__(f"a sound is {times:.2f} times as loud as the SNES can play it")
        self.times = times


BEST_LOOP = Loop()
UNLOOPED = Loop(math.inf)
WHOLE = Loop(math.inf, averages=True)  # the same, also for a sound that is long


@dataclass(frozen=True)
class Sample:
    data: Brr
    rate: float  # Hz
    volume: int  # AddmusicK's v, but it goes on up to LOUDEST
    sustain_rate: int  # of the S-DSP: how fast it fades while it loops, or 0
    power: float = 0.0  # its average, at the volume it plays
    attack: int = INSTANT
    decay: int = FASTEST
    sustain_level: int = NO_FALL
    samples: np.ndarray = field(default_factory=lambda: np.zeros(BLOCK), compare=False, repr=False)  # what is in `data`
    loop: int | None = field(default=None, compare=False)  # where it loops back to

    @property
    def envelope(self) -> Envelope:
        return Envelope(self.attack, self.decay, self.sustain_level, self.sustain_rate)

    def at(self, places: np.ndarray) -> np.ndarray:
        """What the SNES plays at some places in the sample, counted in its samples, without the envelope."""
        end = len(self.samples)
        after_end = np.zeros(interpolation.MIXED)
        if self.loop is not None:
            size, is_after = end - self.loop, places >= end
            since = places[is_after] - self.loop
            places = places.copy()
            places[is_after] = self.loop + (since - times_in(since, size) * size)
            after_end = self.samples[self.loop + np.arange(interpolation.MIXED) % (end - self.loop)]
        samples = np.concatenate([np.zeros(1), self.samples, after_end])
        return interpolation.play(samples, np.minimum(places, end + 1)) / _full_scale(self.volume)


def whole(wave: np.ndarray, seconds: float, gain: float, top: float) -> Sample:
    """A sample without a loop. `gain` turns it up or down, and `top` is the highest frequency to keep."""
    samples, rate = piece(wave, seconds, top)
    samples *= gain
    return _stored(_with_lowest_peak(samples) if _times_too_loud(samples) > 1 else samples, rate)


def _with_lowest_peak(wave: np.ndarray) -> np.ndarray:
    """The same sound, but with the phase of each frequency turned by the angle that gives it the lowest peak.

    You can't hear that, and a hit whose waves all peak at once can be louder then.
    """
    quarter_turn = np.imag(ss.hilbert(wave, 2 * len(wave)))[:len(wave)]
    return min((math.cos(angle) * wave - math.sin(angle) * quarter_turn for angle in PHASES),
               key=lambda turned: abs(turned).max())


def repeated(wave: np.ndarray, seconds: float, gain: float, top: float) -> Sample:
    """A sample that repeats a recording of so many seconds without a gap."""
    count = math.ceil(RATE_RATIO * _brightest(wave, seconds, top) * seconds / BLOCK) * BLOCK
    return _stored(_with_highs(ss.resample(wave, count)) * gain, count / seconds, loop=0)


def piece(wave: np.ndarray, seconds: float, top: float, loops: bool = False) -> tuple[np.ndarray, float]:
    """The samples for the start of a recording, and their rate. They fade out at the end, unless they loop."""
    rate = RATE_RATIO * _brightest(wave, seconds, top)
    count = math.ceil(round(seconds * rate) / BLOCK) * BLOCK
    fade_out = np.clip((count - np.arange(count)) / (FADE_OUT * rate), 0, 1) if not loops else 1
    return _with_highs(_resampled(wave, rate, count)) * fade_out, rate


def one_turn(wave: np.ndarray, hz: float, highest: float) -> tuple[np.ndarray, float]:
    """The samples for one turn of a steady wave at `hz`, and their rate. `highest` is the highest it's played at."""
    count = 8 * math.ceil(2 * HIGHEST / highest / 8)
    spectrum = np.fft.rfft(_resampled(wave, hz * TURN_SAMPLES, TURN_SAMPLES))[:count // 2 + 1]
    spectrum[0] = spectrum[-1] = 0
    turn = _with_highs(np.fft.irfft(spectrum, count) * count / TURN_SAMPLES)
    return np.tile(turn, BLOCK // math.gcd(count, BLOCK)), hz * count


def shared(wave: np.ndarray, rate: float, loop: int | None, gains: list[float]) -> list[Sample]:
    """The same sample for several instruments, each with its own gain."""
    peak = abs(wave).max() * max(gains)
    volumes = range(1, LOUDEST + 1)
    loudest = max((volume for volume in volumes if peak * _full_scale(volume) >= FAINTEST_PEAK), default=1)
    full_scale = max(gains) * _full_scale(loudest)
    data, power = Brr(wave * full_scale, loop), float((wave ** 2).mean())
    return [Sample(data, rate, _nearest_volume(full_scale / gain), 0, power * gain ** 2,
                   samples=wave * full_scale, loop=loop) for gain in gains]


def looped(wave: np.ndarray, hz: float, longest: float, gain: float, top: float,
           envelope: Envelope | None = None, loop: Loop = BEST_LOOP) -> Sample | None:
    """A looped sample of a note at `hz`, for notes up to `longest` seconds.

    It finds the best sustain rate if there is no envelope. Returns None if that fades so fast that AddmusicK can't
    play the start loud enough.
    """
    brightest = _brightest(wave, longest if loop.averages else min(longest, SETTLED), top)
    cycle = 8 * math.ceil(LEAST_RATE_RATIO * brightest / hz / 8)  # in samples; two fill whole blocks
    rate = hz * cycle
    length = LOOP_CYCLES * cycle
    starts = LOOP_STARTS if loop.start is None else np.array([loop.start])
    settled = SETTLED if starts[0] < SETTLED - LEAST_COMPARED else starts[0] + LEAST_COMPARED
    start, best_rate = _best_loop(wave, length, min(longest, settled), rate, starts)
    if envelope is None:
        if longest > SETTLED:
            level = levels(wave)
            best_rate = fade_rate(level[round(start / rate / STEP):round(longest / STEP)], level.max() - GONE)
        envelope = Envelope(sustain_rate=best_rate)
    samples = _attack_and_loop(wave, rate, start, length, envelope, longest if loop.averages else 0) * gain
    return _stored(samples, rate, start, envelope) if _times_too_loud(samples) <= 1 else None


def decibels_per_second(sustain_rate: int) -> float:
    """How much a sustain rate changes the volume."""
    return 20 * np.log10(1 - 1 / 256) * SNES_RATE / RATE_STEPS[sustain_rate]


def fade_rate(level: np.ndarray, gone: float, rates: range = SUSTAIN_RATES) -> int:
    """The sustain rate that follows a volume best, until it's down to `gone`."""
    heard = np.maximum(level, gone)
    time = np.arange(len(heard)) * STEP
    off = [np.maximum(heard[0] + decibels_per_second(rate) * time, gone) - heard for rate in rates]
    return rates[int(np.argmin((np.array(off) ** 2).mean(axis=1)))]


def fade_like(change: np.ndarray, level: np.ndarray, since: float) -> tuple[Envelope, float]:
    """How a loop fades that has to change its volume by so many dB at each STEP, and how much louder it has to be.

    It starts after `since` seconds. `level` is how loud it gets then: louder parts count more, and what is GONE doesn't.
    """
    seconds = np.arange(len(change)) * STEP
    off = change - (curves(FADES, np.maximum(seconds, since)) - curves(FADES, np.array([since])))
    weights = np.where(level > level.max() - GONE, 10 ** (level / 40), 0)
    weights /= weights.sum()
    louder = off @ weights
    errors = np.sqrt((off - louder[:, None]) ** 2 @ weights)
    close = np.flatnonzero(errors <= errors.min() + HARDLY_CLOSER)
    best = max(close, key=lambda index: (FADES[index].plainness, -errors[index]))
    return FADES[best], float(louder[best])


def power_above(sample: Sample, hz: float) -> float:
    """The share of a sample's power that is above a frequency."""
    share = np.fft.rfftfreq(len(sample.samples))
    power = abs(np.fft.rfft(sample.samples)) ** 2 * interpolation.dulled(share) ** 2
    return float(power[share * sample.rate > hz].sum() / power.sum())


def quieter(sample: Sample, decibels: float) -> Sample:
    """The same sample, played this much quieter."""
    volume = _nearest_volume(_full_scale(sample.volume) * 10 ** (decibels / 20))
    return replace(sample, volume=volume, power=sample.power / 10 ** (decibels / 10))


def volume_in_one_speaker(volume: int) -> int:
    """AddmusicK's v for a sound that is as loud in its only speaker as this v makes it in each of two."""
    return _nearest_volume(_full_scale(volume), PAN_SIDE)


def amplification(volume: float) -> int:
    """How much $FA$03 has to add, in 256ths, for a volume above AddmusicK's highest v. AddmusicK squares v."""
    return max(round(256 * ((volume / HIGHEST_VOLUME) ** 2 - 1)), 0)


def _stored(wave: np.ndarray, rate: float, loop: int | None = None, envelope: Envelope = NO_FADE) -> Sample:
    """Make it as loud as it fits, and pick the volume that turns it back down. Raises TooLoudError."""
    if (times := _times_too_loud(wave)) > 1:
        raise TooLoudError(times)
    peak = abs(wave).max()
    volume = next(volume for volume in range(1, LOUDEST + 1) if peak * _full_scale(volume) <= PEAK)
    samples, power = wave * _full_scale(volume), float((wave ** 2).mean())
    return Sample(Brr(samples, loop), rate, volume, envelope.sustain_rate, power, envelope.attack, envelope.decay,
                  envelope.sustain_level, samples, loop)


def _times_too_loud(wave: np.ndarray) -> float:
    """How many times as loud a sample is as the SNES can play it."""
    return abs(wave).max() * _full_scale(LOUDEST) / PEAK


def _nearest_volume(full_scale: float, pan: int = PAN_CENTER) -> int:
    return min(range(1, LOUDEST + 1), key=lambda volume: abs(math.log(_full_scale(volume, pan) / full_scale)))


@cache
def _full_scale(volume: int, pan: int = PAN_CENTER) -> float:
    """The sample value that plays at full scale, with the driver's rounding."""
    level = (VELOCITY * min(volume, HIGHEST_VOLUME) >> 8) * SONG_VOLUME >> 8
    register = (level * level >> 8) * pan >> 8
    register += register * amplification(volume) >> 8
    return 2 ** 28 / (127 * register) if register else math.inf


def _brightest(wave: np.ndarray, seconds: float, top: float) -> float:
    """The highest frequency that matters in the first seconds, up to `top`.

    The start always counts, and later parts if they're as loud.
    """
    count = SNES_RATE // 4
    hz = np.fft.rfftfreq(count, 1 / SNES_RATE)
    parts = np.array([abs(np.fft.rfft(wave[start:start + count], count))[hz < top] ** 2
                      for start in range(0, max(round(seconds * SNES_RATE), 1), count)])
    powers = parts.sum(axis=1)
    left_out = (1 - POWER_KEPT) * np.array([powers[0], *[powers.max()] * (len(parts) - 1)])
    nearly_all = parts.cumsum(axis=1) > (powers - left_out)[:, None]
    return max(float(hz[nearly_all.argmax(axis=1).max()]), min(DULLEST, top))


def _with_highs(wave: np.ndarray) -> np.ndarray:
    """Boost the highs to make up for the SNES dulling them."""
    share = np.fft.rfftfreq(len(wave))
    return np.fft.irfft(np.fft.rfft(wave) / interpolation.dulled(share), len(wave))


@remembered(LAST_WAVES)
def _resampled(wave: np.ndarray, rate: float, count: int) -> np.ndarray:
    """The first `count` samples at any rate, whole number or not."""
    wave = wave[:math.ceil(count / rate * SNES_RATE) + FILTERED]
    fine_rate = SNES_RATE * UPSAMPLING
    fine = ss.resample_poly(wave, UPSAMPLING, 1)
    if rate < SNES_RATE:
        fine = ss.sosfiltfilt(_without_highs(rate), fine)
    positions = np.arange(count, dtype=float) * fine_rate / rate  # as integers, these can get too big
    positions = np.minimum(positions, len(fine) - 1)
    before = positions.astype(int)
    after = np.minimum(before + 1, len(fine) - 1)
    return (fine[after] - fine[before]) * (positions - before) + fine[before]


@cache
def _without_highs(rate: float) -> np.ndarray:
    """The filter that leaves out what a sample with this rate can't hold."""
    return ss.butter(10, CUTOFF * rate, fs=SNES_RATE * UPSAMPLING, output="sos")


def _best_loop(wave: np.ndarray, length: int, longest: float, rate: float, starts: np.ndarray) -> tuple[int, int]:
    """Pick the start of a loop of this length, both in samples, and the sustain rate that follow the original best.

    Takes the earliest start that is nearly as good as the best, to save memory. `starts` is in seconds.
    """
    power = band_power(wave, round(longest / STEP))
    options = []
    for seconds in np.maximum(starts[starts < longest - AFTER_LOOP_START], length / rate):
        start = round(seconds * rate / BLOCK) * BLOCK
        errors = _loop_errors(power[:, round(seconds / STEP):])
        options += [(start, error, sustain_rate) for sustain_rate, error in zip(SUSTAIN_RATES, errors)]
    least_error = min(error for _, error, _ in options)
    start, _, sustain_rate = min(option for option in options if option[1] <= least_error + LOOP_SLACK)
    return start, sustain_rate


def _loop_errors(power: np.ndarray) -> list[float]:
    """How many dB a loop is off on average with each of the sustain rates. Louder parts count more."""
    level = 10 * np.log10(power)
    time = np.arange(power.shape[1]) * STEP
    fades = np.multiply.outer([decibels_per_second(rate) for rate in SUSTAIN_RATES], time)
    off = level - level[:, :1] - fades[:, None]
    return np.sqrt((off ** 2 * power).sum(axis=(1, 2)) / power.sum()).tolist()


def _faded(envelope: Envelope, seconds: np.ndarray) -> np.ndarray:
    """How far an envelope without an attack has changed the volume after some time, in dB."""
    first_speed = decibels_per_second(2 * envelope.decay + 16)
    until = 20 * np.log10((envelope.sustain_level + 1) / 8) / first_speed
    return (first_speed * np.minimum(seconds, until)
            + decibels_per_second(envelope.sustain_rate) * np.maximum(seconds - until, 0))


def _average_turn(turns: np.ndarray) -> np.ndarray:
    """A turn of a wave with the average power of each overtone, that goes on from the first turn."""
    spectra = np.fft.rfft(turns)
    average = np.sqrt((abs(spectra) ** 2).mean(axis=0))
    return np.fft.irfft(average * np.exp(1j * np.angle(spectra[0])), turns.shape[1])


def _attack_and_loop(wave: np.ndarray, rate: float, start: int, length: int, envelope: Envelope,
                     averaged: float) -> np.ndarray:
    """Everything up to the end of the loop, crossfaded so the loop doesn't click.

    The loop has the average tone until so many seconds, if that's later.
    """
    end = start + length
    turns = max(int(averaged * rate - start) // length, 1)
    out = _with_highs(_resampled(wave, rate, start + turns * length + length))
    # Take the fade out, because the S-DSP adds it back
    out *= 10 ** (-_faded(envelope, np.arange(len(out)) / rate) / 20)
    if turns > 1:
        out[start:end] = _average_turn(out[start:start + turns * length].reshape(turns, length))
    mix = np.sin(np.arange(length) / length * np.pi / 2) ** 2
    out[start:end] = out[start:end] * (1 - mix) + out[start - length:start] * mix
    return out[:end]
