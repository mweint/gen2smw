"""Make a BRR attack and sustain or a one-shot at the bandwidth of the recording."""

import math
from dataclasses import dataclass

import numpy as np
from scipy import signal

from gen2smw.emulator import SNES_RATE
from . import brr, interpolation
from .power import GONE, STEP, band_power, levels

TONE, LEVEL = 5.3, 3  # dB, audible differences in colour and level
LOUDNESS = 0.3  # the power of a band's energy that a listener hears as its loudness (Stevens 1957, Psychol. Rev. 64, 153)
NOTICED = 1  # dB, the smallest change in level that's heard (Jesteadt et al. 1977, J. Acoust. Soc. Am. 61, 169)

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
# ADSR1 decay selects even rates 16..30; ADSR2 sustain levels are eighths of full scale.
DECAY, LEVELS = np.indices((8, 8)).reshape(2, -1)
# S-DSP's 11-bit decrement: https://snes.nesdev.org/wiki/DSP_envelopes
ENVELOPE = [2047]
while ENVELOPE[-1]:
    ENVELOPE.append(ENVELOPE[-1] - (ENVELOPE[-1] + 255) // 256)
ENVELOPE = np.array(ENVELOPE)
TURNS = np.array([max(0, np.flatnonzero(ENVELOPE < (level + 1) * 256)[0] - 1) for level in LEVELS])


def _held(time, shape, sustain):
    """Integer ADSR, with counter phase anchored at key-on."""
    period = PERIODS[16 + 2 * DECAY[shape]]
    # DSP tests the next level before the counter fires (SPC_DSP::run_envelope).
    turn = TURNS[shape] * period / SNES_RATE
    steps = (np.minimum(time, turn) * SNES_RATE / period
             + np.maximum(time - turn, 0) * SNES_RATE / PERIODS[sustain])
    return ENVELOPE[np.minimum(np.floor(steps).astype(int), len(ENVELOPE) - 1)] / 2047


SHAPES, RATES = np.indices((len(DECAY), len(PERIODS))).reshape(2, -1)


@np.errstate(divide='ignore')
def _envelopes(steps):
    """Every envelope of the chip in dB at every STEP, worked out once for all loops that are tried."""
    return 20 * np.log10(_held(np.arange(steps) * STEP, SHAPES[:, None], RATES[:, None]))


@np.errstate(divide='ignore', invalid='ignore')
def _envelope(envelopes, relative, floor, stored_time, stored_db):
    """Fit the held fade without sacrificing the attack to sample normalization."""
    model = envelopes - envelopes[:, :1]
    missing = relative - model
    error = np.mean((relative - np.maximum(model, floor)) ** 2, axis=1)
    closest = np.argsort(error)  # the chip fades as much as it can by itself
    for written in (False, True):
        played = model
        if written:
            # Volume commands follow the game both ways, up to the volume that the loudest moment needs. They can't revive silence.
            played = model + np.minimum(missing, missing[:, [relative.argmax()]])
            error = np.mean((relative - np.maximum(played, floor)) ** 2, axis=1)
        for best in closest[error[closest] <= LEVEL ** 2]:
            shape, rate = int(SHAPES[best]), int(RATES[best])
            inverse = stored_db - 20 * np.log10(_held(stored_time, shape, rate))
            if np.max(inverse) <= LEVEL:
                return shape, rate


@np.errstate(divide='ignore')
def nearest(time, fall, weights):
    """The envelope of the chip that's nearest to a fall in dB since the first of these times."""
    envelopes = 20 * np.log10(_held(time, SHAPES[:, None], RATES[:, None]))
    best = ((envelopes - envelopes[:, :1] - fall) ** 2 @ weights).argmin()
    return int(SHAPES[best]), int(RATES[best])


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
        return audio * _held(np.arange(len(audio)) / SNES_RATE, self.shape, self.sustain)


def _rate(wave, top):
    """Find the upper edge of the audible spectrum in the attack."""
    size = SNES_RATE // 4  # a quarter second resolves 4 Hz
    hz = np.fft.rfftfreq(size, 1 / SNES_RATE)
    power = abs(np.fft.rfft(wave[:size], size)[hz < top]) ** 2
    edge = hz[np.argmax(power.cumsum() >= POWER * power.sum())]
    return RATE_RATIO * min(top, max(MIN_TOP, edge))


def _period(power, hz, repeating, wobble, wave):
    """Two cycles include half-frequency operators. SSG-EG and the chip's tremolo can repeat a longer envelope."""
    period = 2 / hz
    lag = period * SNES_RATE
    count = len(wave) - math.ceil(lag)
    if count > 0:
        a = wave[:count] - wave[:count].mean()
        b = np.interp(np.arange(count) + lag, np.arange(len(wave)), wave)
        b -= b.mean()
        energy = np.sqrt(np.sum(a * a) * np.sum(b * b))
        # Gain-normalized cancellation; borrow YIN's 0.1 aperiodicity tolerance,
        # not an audibility threshold: de Cheveigne & Kawahara (2002), sec. II D,
        # https://doi.org/10.1121/1.1458024 . Fractional delay avoids rounding the pitch.
        if energy and 1 - np.sum(a * b) / energy > 0.1:
            # At recorded pitch, PSG's 0.5 s avoids rapid motorboating, not all repetition:
            # Warren et al. (2001), https://doi.org/10.3758/BF03200511 , reports
            # motorboating at 50-250 ms, slower whooshing at 250-1000 ms.
            period = max(period, 0.5)
    if repeating:  # first, because a loop of another length cuts the envelope off, and that's heard more than a vibrato
        peaks, _ = signal.find_peaks(10 * np.log10(power), prominence=LEVEL)
        if len(peaks) >= 2:
            # Estimate the turn across all cycles, retaining sub-frame timing.
            turn = np.polyfit(np.arange(len(peaks)), peaks, 1)[0] * STEP
            return max(period, turn)
    if wobble and len(power) * STEP >= 2 * wobble:  # two turns distinguish it from a swell
        return max(period, max(1, round(wobble * hz / 2)) * 2 / hz)
    return period


def _loop(wave, hz, rate, seconds, repeating, wobble, audible):
    """Earliest level-neutral turn whose tone follows the audible sustain."""
    if seconds < STEP:
        return None
    # The hardware rate acts on instantaneous amplitude. Integrating a fast
    # decay before choosing the rate would move its end by half a window.
    power = 10 ** (levels(wave)[:round(seconds / STEP)] / 10)
    bands = band_power(wave, len(power))
    first = max(round(0.05 / STEP), math.ceil(2 / hz / STEP))
    period = _period(power, hz, repeating, wobble, wave[round(first * STEP * SNES_RATE):])
    length = brr.BLOCK * math.ceil(period * rate / brr.BLOCK)
    rate = length / period
    width = max(1, round(period / STEP))
    floor = power.max() * 10 ** (-GONE / 10)
    last = np.flatnonzero(power >= floor)[-1] + 1
    # Include the first complete quiet window: a held key can already be silent.
    stop = min(len(power), last + round(0.05 / STEP))
    energy = bands[:, :last]
    total = energy.sum(axis=1)
    kept = total > total.sum() * 10 ** (-GONE / 10)
    colour = energy / energy.sum(axis=0)
    loud = np.where(colour > colour.max(axis=0) * 10 ** (-GONE / 10), colour, 0) ** LOUDNESS
    heard = power[:last] >= floor
    time = np.arange(len(wave)) / SNES_RATE
    with np.errstate(divide='ignore'):
        db = 20 * np.log10(abs(wave) / max(abs(wave).max(), np.finfo(float).tiny))
    envelopes = _envelopes(stop)
    if audible > last * STEP + 0.05:
        # A lower note fades more slowly than the recording. No volume command brings back what the chip has faded out.
        envelopes[_held(audible, SHAPES, RATES) < 10 ** (-GONE / 20)] = np.nan
    offs = {}
    for i in range(first, last - width):
        end = round(i * STEP * rate / brr.BLOCK) * brr.BLOCK + length
        if end / rate >= seconds or end // brr.BLOCK * brr.BLOCK_BYTES > brr.MEMORY:
            break
        turn = i + (np.arange(last - i) * STEP % period / STEP).astype(int)
        # The whole note, where its loudest moments count most.
        played = energy[:, :i].sum(axis=1) + colour[:, turn] @ energy[:, i:].sum(axis=0)
        if abs(10 * np.log10(played[kept] / total[kept])).max() <= TONE:
            # Each moment by itself, as if every band were off by this many dB. The whole note alone lets a loop pass that
            # starts while the sound is still bright, because the bright attack is the loudest part.
            off = abs(loud[:, turn] - loud[:, i:]).sum(axis=0) / loud[:, i:].sum(axis=0)
            offs[i] = 10 * np.log10(1 + off[heard[i:]].mean()) / LOUDNESS
    # A sound that never settles gets the earliest loop that isn't heard to be further off than the closest one.
    limit = max(TONE, min(offs.values(), default=0) + NOTICED)
    for i in (i for i in offs if offs[i] <= limit):
        start = round(i * STEP * rate / brr.BLOCK) * brr.BLOCK
        times = np.arange(stop - i)
        target = power[i:stop]
        phase = times * STEP % period / STEP if period > 2 / hz else np.zeros_like(times)
        # Equal phases a turn apart measure the non-repeating level change.
        # Remove that trend, not the within-turn tremolo or repeating envelope.
        level = 10 * np.log10(np.maximum(target, floor))
        slope = (np.interp(period / STEP, times, level) - level[0]) / period
        reference = np.interp(phase, times, target) / 10 ** (slope * phase * STEP / 10)
        relative = 10 * np.log10(np.maximum(target, floor) / np.maximum(reference, floor))
        end = math.ceil((start + length) * SNES_RATE / rate)
        envelope = _envelope(envelopes[:, i:], relative, 10 * np.log10(floor / np.maximum(reference, floor)),
                             np.minimum(time[:end], start / rate),
                             db[:end] - slope * np.maximum(time[:end] - start / rate, 0))
        if envelope:
            return rate, start, length, *envelope, slope
    return None


def _resample(wave, count, rate):
    """Band-limit before resampling, accounting for the S-DSP interpolation kernel."""
    fine = 8  # sub-samples for interpolation at non-integer rates
    audio = signal.resample_poly(wave[:math.ceil(count * SNES_RATE / rate) + SNES_RATE // 10], fine, 1)
    if rate < SNES_RATE:
        filt = signal.butter(10, KNEE * rate, fs=fine * SNES_RATE, output='sos')
        audio = signal.sosfiltfilt(filt, audio)
    audio = np.interp(np.arange(count, dtype=float) * fine * SNES_RATE / rate, np.arange(len(audio)), audio)
    return np.fft.irfft(np.fft.rfft(audio) / interpolation.dulled(np.fft.rfftfreq(count)), count)


def make(wave, seconds, top=TOP, hz=None, repeating=False, ring=0, wobble=None, audible=0):
    """Fit the loop to the held sound, for notes audible this long. Only a one-shot must store the ring."""
    held = wave[:round(seconds * SNES_RATE)]
    rate = _rate(held, top)
    loop = _loop(held, hz, rate, seconds, repeating, wobble, audible) if hz else None
    if loop is None:
        start, shape, sustain = None, 7, 0
        seconds = min(seconds + ring, len(wave) / SNES_RATE)
        wave = wave[:round(seconds * SNES_RATE)]
        count = brr.BLOCK * max(1, math.ceil(seconds * rate / brr.BLOCK))
        samples = _resample(wave, count, rate) * np.minimum(1, (count - np.arange(count)) / (FADE * rate))
    else:
        rate, start, length, shape, sustain, slope = loop
        end = start + length
        samples = _resample(held, end + length, rate)[:end]
        time = np.arange(len(samples)) / rate
        samples /= (_held(np.minimum(time, start / rate), shape, sustain)
                    * 10 ** (slope * np.maximum(time - start / rate, 0) / 20))
        join = min(start, length, round(2 * rate / hz))
        mix = np.sin(np.arange(join) / join * np.pi / 2) ** 2
        tail, head = samples[end-join:end].copy(), samples[start-join:start]
        # Preserve power for noise as well as phase-matched tones: Var(aX+bY).
        correlation = np.dot(tail, head) / max(np.linalg.norm(tail) * np.linalg.norm(head), np.finfo(float).tiny)
        power = (1 - mix) ** 2 + mix ** 2 + 2 * mix * (1 - mix) * correlation
        samples[end-join:end] = (tail * (1 - mix) + head * mix) / np.sqrt(np.maximum(power, np.finfo(float).eps))
    return _encode(samples, rate, start, sustain, shape)


def periodic(wave, seconds, top, shape=7, sustain=0):
    """Put one entire period on a BRR block boundary, tuning for its exact duration."""
    count = brr.BLOCK * max(1, round(seconds * top * RATE_RATIO / brr.BLOCK))
    rate = count / seconds
    samples = _resample(wave, count, rate)
    return _encode(samples - samples.mean(), rate, 0, sustain, shape)


def _encode(samples, rate, start, sustain, shape):
    samples *= brr.PEAK / max(abs(samples).max(), np.finfo(float).eps)
    return Sample(brr.encode(samples, start), samples, rate, start, sustain, shape)
