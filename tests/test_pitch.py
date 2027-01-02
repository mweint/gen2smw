"""A slide ends on the game's pitch, though the driver's own moves by whole semitones."""
from types import SimpleNamespace

import numpy as np
import pytest

from gen2smw import pitch
from gen2smw.beat import Beat
from gen2smw.reading.vgm import RATE


def _end(path):
    last = pitch._slides(np.arange(len(path)) * 2, np.array(path))[-1]
    return last.key + last.fraction / 256


def test_a_long_slide_is_tuned_at_its_end():
    path = np.linspace(60, 63.4, 12)
    assert _end(path) == pytest.approx(63.4, abs=pitch.STILL)


def test_a_slide_under_a_semitone_is_not_a_whole_one():
    assert _end(np.linspace(60, 60.6, 4)) == pytest.approx(60.6, abs=pitch.STILL)


def test_a_small_vibrato_is_kept():
    times = np.arange(90) * RATE // 60  # a write a frame
    hz = 440 * 2 ** (0.06 * np.sin(np.arange(90) / 60 * 5 * 2 * np.pi) / 12)
    part = SimpleNamespace(source=SimpleNamespace(start=0), pitches=list(zip(times, hz)))
    note = SimpleNamespace(part=part, start=0, sounds=144, ticks=144)
    tuning = SimpleNamespace(pitch=lambda hz: 69 + 12 * np.log2(hz / 440))
    written = pitch._pitch(note, tuning, Beat(0.0104, {}, 192, None), 1)
    assert written.vibrato == pytest.approx((256 * 5 * 0.0104, 256 * 0.06), abs=1.5)
    assert len(written.bends) == 1
