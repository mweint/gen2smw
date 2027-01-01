"""A slide ends on the game's pitch, though the driver's own moves by whole semitones."""
import numpy as np
import pytest

from gen2smw import pitch


def _end(path):
    last = pitch._slides(np.arange(len(path)) * 2, np.array(path))[-1]
    return last.key + last.fraction / 256


def test_a_long_slide_is_tuned_at_its_end():
    path = np.linspace(60, 63.4, 12)
    assert _end(path) == pytest.approx(63.4, abs=pitch.STILL)


def test_a_slide_under_a_semitone_is_not_a_whole_one():
    assert _end(np.linspace(60, 60.6, 4)) == pytest.approx(60.6, abs=pitch.STILL)
