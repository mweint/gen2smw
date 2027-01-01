"""Sample timing must not depend on the platform's default integer width."""
import numpy as np
import pytest

from gen2smw.emulator import SNES_RATE
from gen2smw.instruments import interpolation, sample


def test_long_resample_keeps_every_window(monkeypatch):
    # Force Windows/Pyodide's 32-bit default even when pytest runs on 64-bit Linux.
    arange = np.arange

    def narrow(*args, **kwargs):
        kwargs.setdefault('dtype', np.int32)
        return arange(*args, **kwargs)

    monkeypatch.setattr(np, 'arange', narrow)
    rate, seconds = 24000, 2
    time = arange(seconds * SNES_RATE, dtype=float) / SNES_RATE
    wave = (.2 + .3 * time / seconds) * np.sin(2 * np.pi * 200 * time)
    stored = sample._resample(wave, seconds * rate, rate)
    positions = arange(len(wave) - 4, dtype=float) * rate / SNES_RATE
    heard = interpolation.play(np.r_[0, stored, 0, 0, 0], positions)
    width = round(.04 * SNES_RATE)
    for start in range(width, len(heard) - width, width):
        reference = wave[start:start + width]
        port = heard[start:start + width]
        assert 10 * np.log10(np.mean(port ** 2) / np.mean(reference ** 2)) == pytest.approx(0, abs=.1)


def test_long_dac_take_keeps_write_times(monkeypatch):
    from gen2smw import emulator
    from gen2smw.instruments import record
    from gen2smw.reading.drums import Drum
    from gen2smw.reading.vgm import RATE
    from gen2smw.reading import ym2612 as ym

    arange = np.arange

    def narrow(*args, **kwargs):
        kwargs.setdefault('dtype', np.int32)
        return arange(*args, **kwargs)

    monkeypatch.setattr(np, 'arange', narrow)
    logs = []
    monkeypatch.setattr(emulator, 'render', lambda log: logs.append(log) or np.zeros((16, 2)))
    monkeypatch.setattr(sample, 'make', lambda *args: None)
    drum = Drum(bytes([64, 192]) * 30000, 8000)
    record._drum(drum)
    times = [c.time for c in logs[0].commands if c.register == ym.DAC]
    assert times == [round(i * RATE / drum.rate) for i in range(len(drum.samples))]


def test_loop_holds_a_wobble_and_whole_cycles():
    power = np.ones(100)
    time = np.arange(SNES_RATE) / SNES_RATE
    assert sample._period(power, 100, False, 1 / 6, np.sin(2 * np.pi * 100 * time)) == pytest.approx(0.16)
    # Faster than the note itself.
    assert sample._period(power, 40, False, 1 / 70, np.sin(2 * np.pi * 40 * time)) == pytest.approx(2 / 40)


def test_loop_starts_within_the_sound_memory():
    # The sound changes after 5 s, and everything before that is more than the chip holds.
    time = np.arange(7 * SNES_RATE) / SNES_RATE
    wave = np.sin(2 * np.pi * np.where(time < 5, 8000, 1000) * time)
    made = sample.make(wave, 7, hz=1000)
    assert made.loop is None or made.loop // 16 * 9 < 0x10000
