"""Turn a recorded instrument into a SNES sample, looped if it has to sustain."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.signal as ss

from gen2smw.emulator import SNES_RATE
from gen2smw.instruments.brr import BLOCK, PEAK, encode
from gen2smw.instruments.volume import STEP

RATE_RATIO = 2.5  # sample rate / highest frequency kept
CUTOFF = 0.47  # of the sample rate, which can't hold anything above half of it
DULLEST = 3200  # Hz; always keep at least this much
POWER_KEPT = 1 - 1e-4  # the share below the highest frequency that matters
DULLING = 53  # how much the SNES dulls high frequencies: dB, times the square of frequency / sample rate
FADE_OUT = 0.005  # seconds
UPSAMPLING = 8
SONG_VOLUME = 255  # AddmusicK's w
VELOCITY = 0xFC  # what AddmusicK makes of a q that ends in f, as all of ours do
PAN_CENTER = 0x51  # from AddmusicK's pan table
# How many S-DSP samples each sustain rate waits before it takes off another 1/256. Rate 0 never does, and faster
# ones are no use here.
SUSTAIN_STEPS = (0, 2048, 1536, 1280, 1024, 768, 640, 512, 384, 320, 256, 192, 160, 128, 96, 80, 64, 48, 40, 32)
LOOP_STARTS = np.arange(0.05, 0.27, 0.02)  # seconds
SHORTEST_LOOPED = 0.1  # seconds; shorter notes don't get a loop
AFTER_LOOP_START = 0.03  # seconds of the longest note that have to be left where the loop starts
LOOP_SLACK = 1  # dB a loop may be worse than the best one, if it starts earlier


@dataclass(frozen=True)
class Sample:
    data: bytes
    rate: float  # Hz
    volume: int  # AddmusicK's v
    sustain_rate: int  # of the S-DSP: how fast it fades while it loops, or 0
    power: float = 0.0  # its average, at the volume it plays


def whole(wave: np.ndarray, seconds: float, gain: float, top: float) -> Sample:
    """A sample without a loop. `gain` turns it up or down, and `top` is the highest frequency to keep."""
    rate = RATE_RATIO * _brightest(wave, top)
    count = math.ceil(round(seconds * rate) / BLOCK) * BLOCK
    fade_out = np.clip((count - np.arange(count)) / (FADE_OUT * rate), 0, 1)
    return _stored(_with_highs(_resampled(wave, rate, count)) * fade_out * gain, rate)


def looped(wave: np.ndarray, hz: float, longest: float, gain: float, top: float) -> Sample:
    """A looped sample of a note at `hz`, for notes up to `longest` seconds."""
    cycle = max(8, 8 * round(RATE_RATIO * _brightest(wave, top) / hz / 8))  # in samples; two fill whole blocks
    rate = hz * cycle
    start, sustain_rate = _best_loop(wave, longest, rate)
    return _stored(_attack_and_loop(wave, rate, start, 2 * cycle, sustain_rate) * gain, rate, start, sustain_rate)


def _stored(wave: np.ndarray, rate: float, loop: int | None = None, sustain_rate: int = 0) -> Sample:
    """Encode it as loud as it fits, and pick the volume that turns it back down."""
    peak = abs(wave).max()
    volume = next((volume for volume in range(1, 256) if peak * _full_scale(volume) <= PEAK), 255)
    power = float((wave ** 2).mean())
    return Sample(encode(wave * _full_scale(volume), loop), rate, volume, sustain_rate, power)


def _full_scale(volume: int) -> float:
    """The sample value that plays at full scale, with the driver's rounding."""
    level = (VELOCITY * volume >> 8) * SONG_VOLUME >> 8
    register = (level * level >> 8) * PAN_CENTER >> 8
    return 2 ** 28 / (127 * register) if register else math.inf


def _brightest(wave: np.ndarray, top: float) -> float:
    """The highest frequency that matters, up to `top`."""
    count = SNES_RATE // 4
    hz = np.fft.rfftfreq(count, 1 / SNES_RATE)
    power = abs(np.fft.rfft(wave[:count], count))[hz < top] ** 2
    nearly_all = np.cumsum(power) > POWER_KEPT * power.sum()
    return max(float(hz[np.argmax(nearly_all)]), DULLEST)


def _with_highs(wave: np.ndarray) -> np.ndarray:
    """Boost the highs to make up for the SNES dulling them."""
    share = np.fft.rfftfreq(len(wave))
    return np.fft.irfft(np.fft.rfft(wave) * 10 ** (DULLING * share ** 2 / 20), len(wave))


def _resampled(wave: np.ndarray, rate: float, count: int) -> np.ndarray:
    """The first `count` samples at any rate, whole number or not."""
    fine_rate = SNES_RATE * UPSAMPLING
    fine = ss.resample_poly(wave, UPSAMPLING, 1)
    if rate < SNES_RATE:
        fine = ss.sosfiltfilt(ss.butter(10, CUTOFF * rate, fs=fine_rate, output="sos"), fine)
    positions = np.arange(count, dtype=float) * fine_rate / rate  # whole numbers only have 32 bits in the browser
    return np.interp(positions, np.arange(len(fine)), fine)


def _best_loop(wave: np.ndarray, longest: float, rate: float) -> tuple[int, int]:
    """Pick the loop start, in samples, and the sustain rate that follow the original best.

    Takes the earliest start that is nearly as good as the best, to save memory.
    """
    power = _band_power(wave, round(longest / STEP))
    options = []
    for seconds in LOOP_STARTS[LOOP_STARTS < longest - AFTER_LOOP_START]:
        start = round(seconds * rate / BLOCK) * BLOCK
        looped_part = power[:, round(seconds / STEP):]
        options += [(start, _loop_error(looped_part, sustain_rate), sustain_rate)
                    for sustain_rate in range(len(SUSTAIN_STEPS))]
    least_error = min(error for _, error, _ in options)
    start, _, sustain_rate = min(option for option in options if option[1] <= least_error + LOOP_SLACK)
    return start, sustain_rate


def _band_power(wave: np.ndarray, steps: int) -> np.ndarray:
    """The power in eight frequency bands (rows) for the first steps (columns)."""
    size = round(STEP * SNES_RATE)
    _, _, spectrum = ss.stft(wave, SNES_RATE, nperseg=2 * size, noverlap=size)
    edges = np.geomspace(3, len(spectrum) - 1, 8).astype(int)
    return np.add.reduceat(abs(spectrum) ** 2, edges, axis=0)[:, :steps] + 1e-12


def _loop_error(power: np.ndarray, sustain_rate: int) -> float:
    """How many dB a loop that fades this fast is off on average. Louder parts count more."""
    level = 10 * np.log10(power)
    time = np.arange(power.shape[1]) * STEP
    off = level - level[:, :1] - _decibels_per_second(sustain_rate) * time
    return float(np.sqrt((off ** 2 * power).sum() / power.sum()))


def _decibels_per_second(sustain_rate: int) -> float:
    """How much a sustain rate changes the volume."""
    return 20 * np.log10(1 - 1 / 256) * SNES_RATE / SUSTAIN_STEPS[sustain_rate] if sustain_rate else 0.0


def _attack_and_loop(wave: np.ndarray, rate: float, start: int, length: int, sustain_rate: int) -> np.ndarray:
    """Everything up to the end of the loop, crossfaded so the loop doesn't click."""
    end = start + length
    out = _with_highs(_resampled(wave, rate, end + length))
    # Take the fade out, because the S-DSP adds it back
    out *= 10 ** (-_decibels_per_second(sustain_rate) * np.arange(len(out)) / rate / 20)
    mix = np.sin(np.arange(length) / length * np.pi / 2) ** 2
    out[start:end] = out[start:end] * (1 - mix) + out[start - length:start] * mix
    return out[:end]
