import math
from types import SimpleNamespace

import numpy as np
import pytest

from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.sample import Sample
from gen2smw.instruments.tuning import PITCH_TOLERANCE
from gen2smw.reading.fm_notes import Note, frequency
from gen2smw.reading.vgm import FRAME, RATE
from gen2smw.reading.ym2612 import Patch
from gen2smw.score.bends import pitch_and_bend
from gen2smw.score.follow import Written, follow
from gen2smw.score.notation import Slide, ticks_late
from gen2smw.score.placed_note import Bend


def bend(path: np.ndarray) -> Bend:
    return Bend(path, path - PITCH_TOLERANCE, path + PITCH_TOLERANCE)


def played(written: Written, length: int) -> np.ndarray:
    """The pitch that AddmusicK plays on each tick."""
    ticks, now = np.arange(length), np.full(length, written.pitch)
    late, pitch, before = 0, written.pitch, None
    for slide in written.slides:
        late = ticks_late(before, late, slide.at) if before else 0
        begin = slide.at + late
        far, steps = math.floor(slide.pitch) - math.floor(pitch), ticks - begin + 1
        each = math.copysign(256 * abs(far) // slide.ticks, far) / 256  # AddmusicK rounds this down
        line = np.where(steps < slide.ticks, slide.pitch - far + each * steps, slide.pitch)
        now = np.where(ticks >= begin, line, now)
        pitch, before = slide.pitch, slide
    return now


def read(pitches: list[float], instrument: Instrument, end: int) -> Bend | None:
    """The bend of a note that goes to the next pitch on every frame, if a tick is half as long."""
    tick = FRAME / RATE / 2
    clock = SimpleNamespace(frame=2 * tick, ticks=lambda start, seconds: seconds / tick,
                            seconds=lambda start, count: np.arange(count) * tick)
    path = tuple((frame * FRAME, frequency(pitch)) for frame, pitch in enumerate(pitches))
    note = Note(0, 0, end, path, 4, Patch(0, 0, 0, 0, ()), 0, 0, cut=len(pitches) * FRAME)
    return pitch_and_bend(note, instrument, 0.0, clock, 0, 2 * len(pitches))[1]


INSTRUMENT = Instrument(Sample(b"", 32000, 255, 0), 0x0400, 0)


def test_a_short_turn_of_a_bend_is_not_left_out() -> None:
    """It may only go to the last pitch before it, not to the one after, which is much lower."""
    read_bend = read([*[70.0] * 9, 70.5, 71, 69, *[69.0] * 9], INSTRUMENT, end=20 * FRAME)
    assert read_bend.path[20] == 71
    assert read_bend.low[20] == pytest.approx(70.5 - PITCH_TOLERANCE)


@pytest.mark.parametrize("path", [
    np.concatenate([np.full(100, 60.0), np.linspace(60, 67, 600), np.full(100, 67.0)]),
    60 + 12 * np.log2(1 + np.arange(600) / 400),
    np.repeat([60.0, 62.5, 60.0, 57.5] * 50, 4),
])
def test_long_bends_are_followed(path: np.ndarray) -> None:
    path = path.round(2)
    assert abs(played(follow(bend(path)), len(path)) - path).max() <= PITCH_TOLERANCE + 0.01


def test_a_straight_slide_is_one_slide() -> None:
    path = np.concatenate([np.full(24, 60.0), np.linspace(60, 72, 192), np.full(24, 72.0)])
    written = follow(bend(path.round(2)))
    assert (written.pitch, [slide.pitch for slide in written.slides]) == (60, [72])


def test_a_slide_that_is_too_long_for_one_command_is_two() -> None:
    path = np.concatenate([np.full(24, 60.0), np.linspace(60, 84, 480), np.full(24, 84.0)])
    written = follow(bend(path.round(2)))
    assert len(written.slides) > 1
    assert all(slide.ticks <= 255 for slide in written.slides)


def test_a_step_within_a_semitone_is_followed_in_a_bigger_bend() -> None:
    path = np.concatenate([np.full(24, 60.0), np.full(24, 60.5), np.full(24, 63.0)])
    assert follow(bend(path)).slides == (Slide(24, 1, 60.5), Slide(48, 1, 63.0))


def test_a_slide_that_is_read_late_does_not_leave_the_one_before_too_far_off() -> None:
    """Slides to 69 and then 70, right after each other, would stay at 69 while the bend is at 69.4 already."""
    pitches, changes = np.array([68, 69.4, 70, 71, 72]), [33.6, 38.2, 44.2, 51.4]
    early, path, late = (pitches[np.searchsorted(changes, np.arange(72) + frame)] for frame in (-1.5, 0, 1.5))
    low, high = np.minimum(early, path) - PITCH_TOLERANCE, np.maximum(path, late) + PITCH_TOLERANCE
    now = played(follow(Bend(path, low, high)), len(path))
    assert max((low - now).max(), (now - high).max()) <= 0.01
