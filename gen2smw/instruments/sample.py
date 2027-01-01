"""Make a BRR attack and sustain or a one-shot at the bandwidth of the recording."""

import math
from dataclasses import dataclass

import numpy as np
from scipy import signal

from gen2smw.emulator import SNES_RATE
from . import brr, interpolation
from .power import GONE, STEP, band_power, levels

TONE, LEVEL = 5.3, 3  # dB, audible differences in colour and level
MIX = 2.7  # dB in any audible band, since the loop colours every note

TOP = 9600  # Hz, full bandwidth used by the reference porter's Genesis recordings
MIN_TOP = 3200  # Hz, retain the attack even on bass sounds
POWER = 1 - 1e-4  # over 40 dB down, masked by the note
RATE_RATIO = 2.5  # Nyquist plus the transition band
KNEE = 0.47  # of the rate, just below Nyquist, where the low pass starts
FADE = 0.005  # seconds to avoid a click at the end of a one-shot
# S-DSP samples per exponential step. Zero holds indefinitely.
PERIODS = np.array([np.inf, 2048, 1536, 1280, 1024, 768, 640, 512, 384, 320, 256, 192, 160, 128, 96, 80, 64, 48, 40, 32,
                    24, 20, 16, 12, 10, 8, 6, 5, 4, 3, 2, 1])
SLOPES = 20 * np.log10(1 - 1 / 256) * SNES_RATE / PERIODS  # dB/s


# ADSR1 decay selects even rates 16..30. ADSR2 changes to sustain
# at one of eight levels in eighths of full scale.
DECAY = np.repeat(np.arange(8), 8)
LEVELS = np.tile(np.arange(8), 8)
FALL = SLOPES[16 + 2 * DECAY]
BREAK = 20 * np.log10((LEVELS + 1) / 8) / FALL


def _db(time, shape, sustain):
    turn = BREAK[shape]
    return FALL[shape] * np.minimum(time, turn) + SLOPES[sustain] * np.maximum(time - turn, 0)


def _envelope(i, relative, floor, stored_time, stored_db):
    """Fit the held fade without sacrificing the attack to sample normalization."""
    time = (i + np.arange(len(relative))) * STEP
    # Once decay has finished, only the sustain slope matters.
    shapes = np.r_[7, np.flatnonzero((time[0] < BREAK) & (BREAK < time[-1]))]
    turn = np.maximum(BREAK[shapes, None], time[0])
    decay = FALL[shapes, None] * (np.minimum(time, turn) - time[0])
    held = np.maximum(time - turn, 0)
    slope = (held * (relative - decay)).sum(1) / (held ** 2).sum(1)
    rates = abs(slope[:, None] - SLOPES).argmin(axis=1)
    model = decay + SLOPES[rates, None] * held
    error = np.mean((relative - np.maximum(model, floor)) ** 2, axis=1)
    # The chip starts the envelope at key-on. Its inverse must fit through
    # the last sample of the loop, including any decay before the loop.
    eligible = [j for j in np.flatnonzero(error <= LEVEL ** 2)
                if np.max(stored_db - _db(stored_time, shapes[j], rates[j])) <= LEVEL]
    if eligible:
        best = min(eligible, key=error.__getitem__)
        return int(shapes[best]), int(rates[best]), 10 ** (model[best] / 10)


@dataclass(frozen=True)
class Sample:
    data: bytes
    wave: np.ndarray
    rate: float
    loop: int | None
    sustain: int
    shape: int = 7  # instant attack and full sustain level

    @property
    def adsr(self):
        return 0x8F | DECAY[self.shape] << 4, LEVELS[self.shape] << 5 | self.sustain

    def play(self, positions):
        """The S-DSP's interpolation and envelope before the volume registers."""
        end = len(self.wave)
        following = np.zeros(interpolation.MIXED)
        if self.loop is not None:
            following = self.wave[self.loop:self.loop + interpolation.MIXED]
            positions = np.where(positions >= end, self.loop + (positions - end) % (end - self.loop), positions)
        padded = np.r_[0, self.wave, following]
        audio = interpolation.play(padded, np.minimum(positions, end + 1))
        return audio * 10 ** (_db(np.arange(len(audio)) / SNES_RATE, self.shape, self.sustain) / 20)


def _rate(wave, top):
    """Find the upper edge of the audible spectrum in the attack."""
    size = SNES_RATE // 4  # a quarter second resolves 4 Hz
    hz = np.fft.rfftfreq(size, 1 / SNES_RATE)
    power = abs(np.fft.rfft(wave[:size], size)[hz < top]) ** 2
    edge = hz[np.argmax(power.cumsum() >= POWER * power.sum())]
    return RATE_RATIO * min(top, max(MIN_TOP, edge))


def _period(power, hz, repeating, wobble):
    """Two cycles include half-frequency operators. SSG-EG and the chip's tremolo can repeat a longer envelope."""
    if wobble and len(power) * STEP >= 2 * wobble:  # two turns distinguish it from a swell
        return max(1, round(wobble * hz / 2)) * 2 / hz
    if repeating:
        peaks, _ = signal.find_peaks(10 * np.log10(power), prominence=LEVEL)
        if len(peaks) >= 2:
            # Estimate the turn across all cycles, retaining sub-frame timing.
            turn = np.polyfit(np.arange(len(peaks)), peaks, 1)[0] * STEP
            return max(2 / hz, turn)
    return 2 / hz


def _loop(wave, hz, rate, seconds, repeating, wobble):
    """Earliest turn whose tone and S-DSP decay follow the audible sustain."""
    if seconds < STEP:
        return None
    # The hardware rate acts on instantaneous amplitude. Integrating a fast
    # decay before choosing the rate would move its end by half a window.
    power = 10 ** (levels(wave)[:round(seconds / STEP)] / 10)
    bands = band_power(wave, len(power))
    period = _period(power, hz, repeating, wobble)
    length = brr.BLOCK * math.ceil(period * rate / brr.BLOCK)
    rate = length / period
    width = max(1, round(period / STEP))
    first = max(round(0.05 / STEP), math.ceil(2 / hz / STEP))
    floor = power.max() * 10 ** (-GONE / 10)
    last = np.flatnonzero(power >= floor)[-1] + 1
    # Include the first complete quiet window: a held key can already be silent.
    stop = min(len(power), last + round(0.05 / STEP))
    # The attack is identical in the recording and the instrument. Compare
    # both complete notes, so a quiet tail only contributes its own energy.
    energy = np.cumsum(bands[:, :stop], axis=1)
    share = energy[:, -1] / energy[:, -1].sum()
    heard = share > 10 ** (-GONE / 10)
    time = np.arange(len(wave)) / SNES_RATE
    with np.errstate(divide='ignore'):
        db = 20 * np.log10(abs(wave) / max(abs(wave).max(), np.finfo(float).tiny))
    best, choice = np.inf, None
    for i in range(first, last - width):
        start = round(i * STEP * rate / brr.BLOCK) * brr.BLOCK
        if (start + length) / rate >= seconds:
            break
        times = np.arange(stop - i)
        target = power[i:stop]
        phase = times * STEP % period / STEP if period > 2 / hz else np.zeros_like(times)
        reference = np.interp(phase, times, target)
        relative = 10 * np.log10(np.maximum(target, floor) / np.maximum(reference, floor))
        end = math.ceil((start + length) * SNES_RATE / rate)
        envelope = _envelope(i, relative, 10 * np.log10(floor / np.maximum(reference, floor)),
                             time[:end], db[:end])
        if envelope is None:
            continue
        shape, sustain, fade = envelope
        turn = bands[:, i:i + width].mean(axis=1)
        played = energy[:, i - 1] + turn * fade.sum()
        error = max(abs(10 * np.log10(played[heard] / played.sum() / share[heard])))
        if error <= TONE and error < best:
            best, choice = error, (rate, start, length, shape, sustain)
            if best <= MIX:
                break
    return choice


def _resample(wave, count, rate):
    """Band-limit before resampling, accounting for the S-DSP interpolation kernel."""
    fine = 8  # sub-samples for interpolation at non-integer rates
    audio = signal.resample_poly(wave[:math.ceil(count * SNES_RATE / rate) + SNES_RATE // 10], fine, 1)
    if rate < SNES_RATE:
        filt = signal.butter(10, KNEE * rate, fs=fine * SNES_RATE, output='sos')
        audio = signal.sosfiltfilt(filt, audio)
    audio = np.interp(np.arange(count, dtype=float) * fine * SNES_RATE / rate, np.arange(len(audio)), audio)
    return np.fft.irfft(np.fft.rfft(audio) / interpolation.dulled(np.fft.rfftfreq(count)), count)


def make(wave, seconds, top=TOP, hz=None, repeating=False, ring=0, wobble=None):
    """Fit the loop to the held sound. Only a one-shot must store the ring."""
    held = wave[:round(seconds * SNES_RATE)]
    rate = _rate(held, top)
    loop = _loop(held, hz, rate, seconds, repeating, wobble) if hz else None
    if loop is None:
        start, shape, sustain = None, 7, 0
        seconds = min(seconds + ring, len(wave) / SNES_RATE)
        wave = wave[:round(seconds * SNES_RATE)]
        count = brr.BLOCK * max(1, math.ceil(seconds * rate / brr.BLOCK))
        samples = _resample(wave, count, rate) * np.minimum(1, (count - np.arange(count)) / (FADE * rate))
    else:
        rate, start, length, shape, sustain = loop
        end = start + length
        samples = _resample(held, end + length, rate)[:end]
        samples *= 10 ** (-_db(np.arange(len(samples)) / rate, shape, sustain) / 20)
        join = min(start, length, round(2 * rate / hz))
        mix = np.sin(np.arange(join) / join * np.pi / 2) ** 2
        samples[end-join:end] = samples[end-join:end] * (1 - mix) + samples[start-join:start] * mix
    return _encode(samples, rate, start, sustain, shape)


def periodic(wave, seconds, top, sustain=0):
    """Put one entire period on a BRR block boundary, tuning for its exact duration."""
    count = brr.BLOCK * max(1, round(seconds * top * RATE_RATIO / brr.BLOCK))
    rate = count / seconds
    samples = _resample(wave, count, rate)
    return _encode(samples - samples.mean(), rate, 0, sustain, 7)


def _encode(samples, rate, start, sustain, shape):
    samples *= brr.PEAK / max(abs(samples).max(), np.finfo(float).eps)
    return Sample(brr.encode(samples, start), samples, rate, start, sustain, shape)
