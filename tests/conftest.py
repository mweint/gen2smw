"""Small register logs and a deterministic tone stand in for the browser's libgme."""

import numpy as np
import pytest

from gen2smw import emulator
from gen2smw.reading import ym2612 as ym
from gen2smw.reading.vgm import RATE, Command, Log


@pytest.fixture
def log():
    commands = []
    for i, level in enumerate((0, 8, 0, 8)):
        start = i * RATE // 2
        writes = [(ym.ALGORITHM, 0), (ym.ATTENUATION + 12, level), (ym.PANNING, ym.Speakers.LEFT),
                  *ym.pitch_writes(4, 220, 0), (ym.KEY, 0xf0)]
        commands.extend(Command(start, 0, register, value) for register, value in writes)
        commands.append(Command(start + RATE // 4, 0, ym.KEY, 0))
    return Log(tuple(commands), RATE * 2)


@pytest.fixture
def renders(monkeypatch):
    calls = []

    def render(log):
        calls.append(log)
        t = np.arange(round(log.length / RATE * emulator.SNES_RATE)) / emulator.SNES_RATE
        wave = np.sin(2 * np.pi * 220 * t)
        if log.length == 2 * RATE:
            wave *= np.where(t % 1 < 0.5, 1, 0.5) * (t % 0.5 < 0.25)
        else:
            wave[t >= 1] = 0
        return np.column_stack([wave, wave])

    monkeypatch.setattr(emulator, 'render', render)
    monkeypatch.setattr(emulator, 'voices', lambda log, numbers: dict.fromkeys(numbers, render(log)[:, 0]))
    return calls


@pytest.fixture
def song(log, renders):
    from gen2smw.reading.song import read_song
    return read_song(log)


@pytest.fixture
def bank(song):
    from gen2smw.instruments.record import record
    return record(song)
