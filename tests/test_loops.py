import pytest

from gen2smw.loops.folding import fold
from gen2smw.loops.steps import Loop, Step, steps_in
from gen2smw.score.notation import FULL_GATE, Event

BAR = 192  # ticks


def note(pitch: int, ticks: int = 48) -> Step:
    return Step(ticks, Event(0, ticks, FULL_GATE, 0, pitch), 3, 2)


def bars(letters: str) -> list[Step]:
    """Each letter is a bar of four notes."""
    return [note(10 * ord(letter) + beat) for letter in letters for beat in range(4)]


def loops(steps: list[Step]) -> list[Loop]:
    [parts] = fold([steps], BAR, BAR // 4)
    return [part for part in parts if isinstance(part, Loop)]


@pytest.mark.parametrize("letters", ["abab", "abcabdabe", "abecdfabcd", "aabaabaacaaab" * 2])
def test_loops_play_the_same_notes(letters: str) -> None:
    steps = bars(letters)
    [parts] = fold([steps], BAR, BAR // 4)
    assert steps_in(parts) == steps
    assert len(parts) < len(steps)


def test_a_phrase_that_grows_plays_the_same_notes() -> None:
    steps = [note(pitch, 24) for pitch in (2, 2, 3, 2, 1, 4, 1, 5, 8, 2, 3, 2, 1, 4, 1, 5)]
    [parts] = fold([steps], BAR, BAR // 4)
    assert steps_in(parts) == steps
    assert len(loops(steps)) == 2


def test_bars_that_repeat_right_away_are_one_loop() -> None:
    [loop] = loops(bars("abababcd"))
    assert (loop.body, loop.times) == (tuple(bars("ab")), 3)


def test_a_phrase_that_comes_back_later_is_played_again() -> None:
    assert [loop.body for loop in loops(bars("abcdefghabcd"))] == [tuple(bars("abcd"))] * 2


def test_a_phrase_is_shared_between_channels() -> None:
    channels = fold([bars("abcdef"), bars("ghijabcd")], BAR, BAR // 4)
    shared = [part.body for parts in channels for part in parts if isinstance(part, Loop)]
    assert shared == [tuple(bars("abcd"))] * 2


def test_a_phrase_with_two_endings_stops_before_the_ending() -> None:
    tune = [note(pitch) for pitch in range(6)]
    steps = [*tune, note(10), note(11), *tune, note(20), note(21)]
    assert [loop.body for loop in loops(steps)] == [tuple(tune)] * 2


def test_half_a_bar_is_only_a_phrase_if_it_comes_three_times() -> None:
    def song(times: int) -> list[Step]:
        riff = [note(pitch, 24) for pitch in range(4)]
        return [step for time in range(times) for step in (*riff, note(9 + time, 96))]

    assert len(loops(song(2))) == 0
    assert len(loops(song(3))) == 3


@pytest.mark.parametrize(("times", "looped"), [(3, 0), (4, 1)])
def test_a_drum_roll_is_only_a_loop_if_all_of_it_is(times: int, looped: int) -> None:
    kick, snare = (Step(12, Event(0, 12, FULL_GATE, drum, 60), 2, 2) for drum in range(2))
    steps = [*[kick, snare] * times, note(1, 24 * (8 - times))]
    assert len(loops(steps)) == looped
