import math
from collections import Counter

import numpy as np
import pytest
from build_vgm import A4, KEY_OFF, KEY_ON, SPEAKERS_ON, fm, vgm_file, wait

from gen2smw.emulator import SNES_RATE
from gen2smw.instruments.brr import encode
from gen2smw.instruments.make import make_instruments
from gen2smw.instruments.tuning import RECORDED_PITCH, dsp_pitch, tune
from gen2smw.reading import vgm
from gen2smw.reading.fm_notes import frequency
from gen2smw.reading.song import read_song


def decode(data: bytes) -> np.ndarray:
    """Plays BRR the way the SNES does, without its two-byte header."""
    filters = (0, 0), (15 / 16, 0), (61 / 32, -15 / 16), (115 / 64, -13 / 16)
    samples = [0.0, 0.0]
    for start in range(2, len(data), 9):
        header, *steps = data[start:start + 9]
        last, before = filters[header >> 2 & 3]
        for step in (nibble for pair in steps for nibble in (pair >> 4, pair & 15)):
            signed = step - 16 if step > 7 else step
            samples.append(signed * 2 ** (header >> 4) / 2 + last * samples[-1] + before * samples[-2])
    return np.array(samples[2:])


def test_an_encoded_sample_sounds_like_the_original() -> None:
    time = np.arange(1600) / SNES_RATE
    wave = 10000 * np.sin(2 * np.pi * 440 * time) + 2000 * np.sin(2 * np.pi * 3000 * time)
    noise = decode(encode(wave)) - wave
    assert np.std(noise) < 0.02 * np.std(wave)


def test_a_loop_is_marked_in_the_sample() -> None:
    data = encode(np.zeros(64), loop=32)
    assert int.from_bytes(data[:2], "little") == 2 * 9  # the block it goes back to, in bytes
    assert [header & 3 for header in data[2::9]] == [2, 2, 2, 3]


def cents_off(written: int, multiplier: int, rate: float) -> float:
    """How much faster or slower than `rate` AddmusicK plays a sample."""
    return 1200 * math.log2(dsp_pitch(written, multiplier) / RECORDED_PITCH * SNES_RATE / rate)


def test_o4_c_is_middle_c() -> None:
    """With a multiplier of 4, for a sample with 64 samples per cycle."""
    assert cents_off(60, 0x400, 64 * 261.63) == pytest.approx(0, abs=5)


@pytest.mark.parametrize("lowest", [24, 45, 60])
def test_an_instrument_is_in_tune(lowest: int) -> None:
    rates = {pitch: 48 * frequency(pitch) for pitch in range(lowest, lowest + 18)}
    multiplier, raised = tune(rates, Counter(rates), max(rates))
    for pitch, rate in rates.items():
        assert abs(cents_off(pitch + raised, multiplier, rate)) < 10


def test_long_notes_far_apart_can_share_an_instrument() -> None:
    """If they don't fade out. These are held for longer than an instrument is recorded."""
    a6 = fm(0xA4, 0x34) + fm(0xA0, 0x3B)
    notes = b"".join(pitch + KEY_ON + wait(1.45) + KEY_OFF + wait(0.05) for pitch in (A4, a6, A4, a6))
    song = read_song(vgm.read(vgm_file(SPEAKERS_ON + notes, loop=0)))
    [instrument], _ = make_instruments(song, gain=1, top=8000)
    assert instrument.audible_samples == math.inf  # it has a loop
