from itertools import pairwise

import numpy as np
import pytest

from gen2smw.reading.fm_notes import Note, midi
from gen2smw.reading.game_vibrato import with_vibrato
from gen2smw.reading.vgm import FRAME, RATE
from gen2smw.reading.ym2612 import Patch

PATCH = Patch(0, 0, 0, 0, ())
UP_AND_DOWN = [13, 26, 39, 26, 13, 0, -13, 0]  # one turn, from the frame after it's in the middle


def note(cents: list[float]) -> Note:
    """A note with a pitch for each frame, in cents from the first one."""
    pitches = [(0, 440.0)]
    for frame, (before, now) in enumerate(pairwise(cents), 1):
        if now != before:
            pitches.append((frame * FRAME, 440 * 2 ** (now / 1200)))
    return Note(0, 0, len(cents) * FRAME, tuple(pitches), 4, PATCH, 0, 0)


def cents(one: Note) -> list[tuple[int, float]]:
    """When a note goes to each pitch, in frames and cents."""
    return [(round(time / FRAME), pytest.approx(100 * (midi(hz) - midi(440)), abs=1)) for time, hz in one.pitches]


def test_a_note_can_start_low_in_its_vibrato() -> None:
    """It starts half a depth below the middle, and goes up through that a frame later."""
    [read] = with_vibrato([note([0, *UP_AND_DOWN * 4])])
    hz, depth, wait, center = read.own_vibrato
    assert (hz, depth, center) == (pytest.approx(RATE / FRAME / 8, rel=0.01), pytest.approx(26, abs=1), 13)
    assert wait == pytest.approx(1.5 * FRAME / RATE, abs=0.2 * FRAME / RATE)
    assert read.pitches == ((0, 440.0),)
    assert not read.later_vibratos


def test_a_slide_can_end_in_vibrato() -> None:
    slide = [25 * frame for frame in range(9)]
    around = [200 + step - 13 for step in UP_AND_DOWN[1:] + UP_AND_DOWN * 4]
    [read] = with_vibrato([note(slide + around)])
    assert read.own_vibrato is None
    [(start, vibrato)] = read.later_vibratos
    assert start == pytest.approx(9 * FRAME, abs=2 * FRAME)
    assert vibrato.cents == pytest.approx(26, abs=1)
    assert cents(read)[:8] == [(frame, 25 * frame) for frame in range(8)]
    assert cents(read)[-1][1] == 200


def test_the_depth_can_change_within_a_note() -> None:
    deep, soft = np.array([0, *UP_AND_DOWN * 4]), np.array([0, *UP_AND_DOWN * 2]) / 2
    [read] = with_vibrato([note([*deep, *(soft + 7)])])
    assert read.own_vibrato.cents == pytest.approx(26, abs=1)
    assert [(round(time / FRAME), vibrato.cents) for time, vibrato in read.later_vibratos] == [(33, 13)]


def test_a_vibrato_can_start_over_in_the_middle_of_a_turn() -> None:
    """It does so twice, but the second time it's back where it started, so you can't tell."""
    turn = [13, 26, 39, 26, 13, 0, -13, 0]
    [read] = with_vibrato([note([0, *turn * 4, *turn[:4], 0, *turn * 3, 13])])
    [(time, again)] = read.later_vibratos
    assert round(time / FRAME) == 37
    assert read.own_vibrato.starts_over_as(again)


def test_a_note_that_ends_too_soon_has_the_vibrato_of_the_others() -> None:
    long, short = with_vibrato([note([0, *UP_AND_DOWN * 4]), note([0, *UP_AND_DOWN[:3]])])
    assert short.own_vibrato == long.own_vibrato
    assert len(short.pitches) == 1


def test_notes_share_a_vibrato_if_you_hardly_hear_the_difference() -> None:
    depths = [(1.0, 26), (1.3, 34), (2.5, 65)]  # with how deep they are in cents
    read = with_vibrato([note([0, *(share * step for step in UP_AND_DOWN * 4)]) for share, _ in depths])
    first, second, deepest = (one.own_vibrato.cents for one in read)
    assert first == second == pytest.approx(30, abs=1)
    assert deepest == pytest.approx(65, abs=2)


@pytest.mark.parametrize("bend", [[0, 13, 26, 39], [*range(0, 900, 3)], [0, 50, 100, 50, 0, 0, 0, 0, 0, 0]])
def test_a_bend_is_not_vibrato(bend: list[float]) -> None:
    assert with_vibrato([note(bend)]) == [note(bend)]


def test_a_vibrato_can_be_a_sine_wave() -> None:
    """It stays at the top and bottom for a frame. AddmusicK plays the triangle wave that is closest to it."""
    round_wave = [round(30 * np.sin(2 * np.pi * frame / 10)) for frame in range(60)]
    [read] = with_vibrato([note([0] * 20 + round_wave)])
    [(start, vibrato)] = read.later_vibratos
    assert (vibrato.hz, vibrato.cents) == (pytest.approx(6, rel=0.02), pytest.approx(34, abs=1))
    assert start / FRAME == pytest.approx(20, abs=1.5)
    assert read.pitches == ((0, 440.0),)
