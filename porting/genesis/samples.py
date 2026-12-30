"""Turn a rendered instrument into a SNES sample, looped if it has to sustain."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.signal as ss

from porting.genesis import brr
from porting.genesis.chip import RATE

FRAME = 0.01  # seconds
RATIO = 2.5  # sample rate / highest frequency kept
DULLEST = 3200  # Hz; always keep at least this much
DULLING = 53  # how much the SNES dulls high frequencies, in dB
END = 0.005  # seconds of fade-out
MASTER = 255  # the song's volume, AddmusicK's w
# Samples per step for each S-DSP sustain rate; faster ones are no use here
FADES = (0, 2048, 1536, 1280, 1024, 768, 640, 512, 384, 320, 256, 192, 160, 128, 96, 80, 64, 48, 40, 32)
LOOP_STARTS = np.arange(0.05, 0.27, 0.02)  # seconds


@dataclass(frozen=True)
class Sample:
    data: bytes
    rate: float  # Hz
    volume: int  # AddmusicK's v
    fade: int  # S-DSP sustain rate


def whole(wave: np.ndarray, seconds: float, top: float, gain: float) -> Sample:
    """A sample without a loop. `top` is the highest frequency to keep."""
    rate = RATIO * _brightest(wave, top)
    count = math.ceil(round(seconds * rate) / brr.BLOCK) * brr.BLOCK
    end = np.clip((count - np.arange(count)) / (END * rate), 0, 1)
    return _stored(_lifted(_resampled(wave, rate, count)) * end * gain, rate)


def looped(wave: np.ndarray, hz: float, longest: float, top: float, gain: float) -> Sample:
    """A looped sample of a note at `hz`, for notes up to `longest` seconds."""
    turn = 2 * max(8, 8 * round(RATIO * _brightest(wave, top) / hz / 8))  # two cycles
    rate = hz * turn / 2
    start, fade = _loop(wave, longest, rate)
    return _stored(_joined(wave, rate, start, turn, fade) * gain, rate, start, fade)


def _stored(wave: np.ndarray, rate: float, loop: int | None = None, fade: int = 0) -> Sample:
    """Encode it as loud as it fits, and pick the volume that turns it back down."""
    peak = abs(wave).max()
    volume = next((v for v in range(1, 256) if peak * _full_scale(v) <= brr.PEAK), 255)
    return Sample(brr.encode(wave * _full_scale(volume), loop), rate, volume, fade)


def _full_scale(volume: int) -> float:
    """The sample value that plays at full scale, with the driver's rounding."""
    level = (0xFC * volume >> 8) * MASTER >> 8
    register = (level * level >> 8) * 0x51 >> 8  # 0x51 is the center of the pan table
    return 2 ** 28 / (127 * register) if register else math.inf


def _brightest(wave: np.ndarray, top: float) -> float:
    """The highest frequency that matters, up to `top`."""
    hz = np.fft.rfftfreq(RATE // 4, 1 / RATE)
    power = abs(np.fft.rfft(wave[:RATE // 4], RATE // 4))[hz < top] ** 2
    return max(float(hz[np.argmax(np.cumsum(power) > (1 - 1e-4) * power.sum())]), DULLEST)


def _lifted(wave: np.ndarray) -> np.ndarray:
    """Boost the highs to make up for the SNES dulling them."""
    share = np.fft.rfftfreq(len(wave))
    return np.fft.irfft(np.fft.rfft(wave) * 10 ** (DULLING * share ** 2 / 20), len(wave))


def _resampled(wave: np.ndarray, rate: float, count: int) -> np.ndarray:
    """Resample to any rate, whole number or not."""
    up = 8
    fine = ss.resample_poly(wave, up, 1)
    if rate < RATE:
        fine = ss.sosfiltfilt(ss.butter(10, 0.47 * rate, fs=RATE * up, output="sos"), fine)
    return np.interp(np.arange(count) * RATE * up / rate, np.arange(len(fine)), fine)


def _fading(fade: int) -> float:
    """Sustain rate in dB per second."""
    return 20 * np.log10(1 - 1 / 256) * RATE / FADES[fade] if fade else 0.0


def _loop(wave: np.ndarray, longest: float, rate: float) -> tuple[int, int]:
    """Pick a loop start and fade that follow the original best.

    Takes the earliest start within 1 dB of the best, to save memory.
    """
    size = round(FRAME * RATE)
    _, _, spectrum = ss.stft(wave, RATE, nperseg=2 * size, noverlap=size)
    edges = np.geomspace(3, len(spectrum) - 1, 8).astype(int)
    power = np.add.reduceat(abs(spectrum) ** 2, edges, axis=0)[:, :round(longest / FRAME)] + 1e-12
    level = 10 * np.log10(power)
    results = []
    for start in LOOP_STARTS[LOOP_STARTS < longest - 0.03]:
        at = round(start / FRAME)
        weight = power[:, at:]
        time = np.arange(weight.shape[1]) * FRAME
        for fade in range(len(FADES)):
            off = level[:, at:] - level[:, at:at + 1] - _fading(fade) * time
            error = float(np.sqrt((off ** 2 * weight).sum() / weight.sum()))
            results.append((error, round(start * rate / brr.BLOCK) * brr.BLOCK, fade))
    best = min(results)[0]
    start, _, fade = min((start, error, fade) for error, start, fade in results if error <= best + 1)
    return start, fade


def _joined(wave: np.ndarray, rate: float, start: int, turn: int, fade: int) -> np.ndarray:
    """The attack plus one turn of the loop, crossfaded so the loop doesn't click."""
    x = _lifted(_resampled(wave, rate, start + 2 * turn))
    x *= 10 ** (-_fading(fade) * np.arange(len(x)) / rate / 20)  # the S-DSP adds the fade back
    mix = np.sin(np.arange(turn) / turn * np.pi / 2) ** 2
    end = start + turn
    x[end - turn:end] = x[end - turn:end] * (1 - mix) + x[start - turn:start] * mix
    return x[:end]
