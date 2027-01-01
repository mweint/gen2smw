"""Make a BRR attack and sustain or a one-shot at the bandwidth of the recording."""

import math
from dataclasses import dataclass

import numpy as np
from scipy import signal

from gen2smw.emulator import SNES_RATE
from . import brr, interpolation
from .power import STEP, band_power

TOP = 9600  # Hz, full bandwidth used by the reference porter's Genesis recordings
MIN_TOP = 3200  # Hz, retain the attack even on bass sounds
POWER = 1 - 1e-4  # over 40 dB down, masked by the note
RATE_RATIO = 2.5  # Nyquist plus the transition band
FADE = 0.005  # seconds to avoid a click at the end of a one-shot
# S-DSP samples per exponential step. Zero holds indefinitely.
PERIODS = np.array([np.inf, 2048, 1536, 1280, 1024, 768, 640, 512, 384, 320, 256, 192, 160, 128, 96, 80, 64, 48, 40, 32,
                    24, 20, 16, 12, 10, 8, 6, 5, 4, 3, 2, 1])
SLOPES = 20 * np.log10(1 - 1 / 256) * SNES_RATE / PERIODS  # dB/s


@dataclass(frozen=True)
class Sample:
    data: bytes
    wave: np.ndarray
    rate: float
    loop: int | None
    sustain: int

    def play(self, positions):
        """The S-DSP's interpolation and envelope before the volume registers."""
        end = len(self.wave)
        following = np.zeros(interpolation.MIXED)
        if self.loop is not None:
            following = self.wave[self.loop:self.loop + interpolation.MIXED]
            positions = np.where(positions >= end, self.loop + (positions - end) % (end - self.loop), positions)
        padded = np.r_[0, self.wave, following]
        audio = interpolation.play(padded, np.minimum(positions, end + 1))
        return audio * 10 ** (SLOPES[self.sustain] * np.arange(len(audio)) / SNES_RATE / 20)


def _rate(wave, top):
    """Find the upper edge of the audible spectrum in the attack."""
    size = SNES_RATE // 4  # a quarter second resolves 4 Hz
    hz = np.fft.rfftfreq(size, 1 / SNES_RATE)
    power = abs(np.fft.rfft(wave[:size], size)[hz < top]) ** 2
    edge = hz[np.argmax(power.cumsum() >= POWER * power.sum())]
    return RATE_RATIO * min(top, max(MIN_TOP, edge))


def _loop(wave, hz, rate, seconds):
    """Minimize power-weighted spectral error over the sustain, in dB."""
    # Two cycles also preserve operators at half the fundamental.
    length = brr.BLOCK * math.ceil(2 * rate / hz / brr.BLOCK)
    rate = length * hz / 2
    power = band_power(wave, round(seconds / STEP))
    options = []
    # After the first 50 ms attack, at one hearing window intervals through the first quarter second.
    for time in np.arange(0.05, min(0.26, seconds - STEP), 2 * STEP):
        start = max(length, round(time * rate / brr.BLOCK) * brr.BLOCK)
        bands = power[:, round(start / rate / STEP):]
        if not bands.size:
            continue
        fades = np.outer(SLOPES, np.arange(bands.shape[1]) * STEP)
        off = 10 * np.log10(bands / bands[:, :1]) - fades[:, None]
        errors = (bands * off ** 2).sum(axis=(1, 2)) / bands.sum()
        options.append((errors.min(), start, int(errors.argmin())))
    _, start, sustain = min(options)
    return rate, start, length, sustain


def _resample(wave, count, rate):
    """Band-limit before resampling, accounting for the S-DSP interpolation kernel."""
    fine = 8  # sub-samples for interpolation at non-integer rates
    audio = signal.resample_poly(wave[:math.ceil(count * SNES_RATE / rate) + SNES_RATE // 10], fine, 1)
    if rate < SNES_RATE:
        # Tenth-order low pass with its knee just below Nyquist.
        filt = signal.butter(10, 0.47 * rate, fs=fine * SNES_RATE, output='sos')
        audio = signal.sosfiltfilt(filt, audio)
    audio = np.interp(np.arange(count) * fine * SNES_RATE / rate, np.arange(len(audio)), audio)
    return np.fft.irfft(np.fft.rfft(audio) / interpolation.dulled(np.fft.rfftfreq(count)), count)


def make(wave, seconds, top=TOP, hz=None):
    rate = _rate(wave, top)
    if hz is None:
        start, sustain = None, 0
        count = brr.BLOCK * max(1, math.ceil(seconds * rate / brr.BLOCK))
        samples = _resample(wave, count, rate) * np.minimum(1, (count - np.arange(count)) / (FADE * rate))
    else:
        rate, start, length, sustain = _loop(wave, hz, rate, seconds)
        end = start + length
        samples = _resample(wave, end + length, rate)
        samples *= 10 ** (-SLOPES[sustain] * np.arange(len(samples)) / rate / 20)
        mix = np.sin(np.arange(length) / length * np.pi / 2) ** 2
        samples[start:end] = samples[start:end] * (1 - mix) + samples[start-length:start] * mix
        samples = samples[:end]
    return _encode(samples, rate, start, sustain)


def periodic(wave, seconds, top, sustain=0):
    """Put one entire period on a BRR block boundary, tuning for its exact duration."""
    count = brr.BLOCK * max(1, round(seconds * top * RATE_RATIO / brr.BLOCK))
    rate = count / seconds
    samples = _resample(wave, count, rate)
    return _encode(samples - samples.mean(), rate, 0, sustain)


def _encode(samples, rate, start, sustain):
    samples *= brr.PEAK / max(abs(samples).max(), np.finfo(float).eps)
    return Sample(brr.encode(samples, start), samples, rate, start, sustain)
