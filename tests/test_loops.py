import pytest

from gen2smw.loops.folding import fold
from gen2smw.loops.steps import Loop, Step, steps_in
from gen2smw.score.notation import FULL_GATE, Event, Slide

BAR = 192  # ticks


def note(pitch: int, ticks: int = 48) -> Step:
    return Step(ticks, Event(0, ticks, FULL_GATE, 0, pitch), 3, 2)


def bars(letters: str) -> list[Step]:
    """Each letter is a bar of four notes, with other steps between them than in the other ones."""
    return [note(beat * (ord(letter) - ord("a") + 1)) for letter in letters for beat in range(1, 5)]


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


def test_a_phrase_can_start_after_a_pickup_note() -> None:
    """The first note is different, and so is the end."""
    phrase = [note(60, 36), *(note(pitch) for pitch in range(61, 67))]
    first, second = ([note(pickup, 12), *phrase, note(end, 432)] for pickup, end in ((50, 40), (52, 42)))
    assert [loop.body for loop in loops([*first, *second])] == [tuple(phrase)] * 2


def test_a_phrase_leaves_out_the_one_note_that_is_different() -> None:
    tune = [note(60 + beat * beat % 23) for beat in range(16)]
    ends = [*tune[:-1], note(40), *bars("abcd"), *tune[:-1], note(42)]
    assert [loop.body for loop in loops(ends)] == [tuple(tune[:-1])] * 2
    starts = [note(40), *tune[1:], *bars("abcd"), note(42), *tune[1:]]
    assert [loop.body for loop in loops(starts)] == [tuple(tune[1:])] * 2


def test_a_phrase_does_not_go_on_for_less_than_half_a_bar() -> None:
    tune = [note(pitch) for pitch in range(5)]
    steps = [*tune, note(10), note(11), note(12), *tune, note(20), note(21), note(22)]
    assert [loop.body for loop in loops(steps)] == [tuple(tune[:4])] * 2


def test_a_beat_that_repeats_for_more_than_a_bar_can_start_anywhere() -> None:
    kick, snare = note(1, 24), note(2, 24)
    [loop] = loops([note(0, 36), *[kick, snare] * 5, note(3, 108)])
    assert (loop.body, loop.times) == ((kick, snare), 5)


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


def test_a_phrase_can_be_played_higher_or_lower() -> None:
    tune = [note(pitch, 24) for pitch in (60, 62, 64, 65, 67, 65, 64, 62)]
    lower = [step.moved(-12) for step in tune]
    steps = [*tune, *bars("a"), *lower, *bars("b")]
    [parts] = fold([steps], BAR, BAR // 4)
    assert steps_in(parts) == steps
    assert [(loop.body, loop.moved) for loop in loops(steps)] == [(tuple(tune), 0), (tuple(tune), -12)]


def test_a_phrase_is_written_as_high_as_it_is_first() -> None:
    """Even if it's played more often higher."""
    tune = [note(pitch, 24) for pitch in (60, 62, 64, 65, 67, 65, 64, 62)]
    higher = [step.moved(5) for step in tune]
    steps = [*tune, *bars("a"), *higher, *bars("b"), *higher, *bars("c")]
    assert [(loop.body, loop.moved) for loop in loops(steps)] == [(tuple(tune), 0), (tuple(tune), 5), (tuple(tune), 5)]


def test_a_phrase_that_slides_is_only_played_as_it_is() -> None:
    """AddmusicK's $FA$02 doesn't change where slides go."""
    half = [note(pitch, 24) for pitch in (60, 62, 64)]

    def tune(up: int) -> list[Step]:
        slide = Step(48, Event(0, 48, FULL_GATE, 0, 65 + up, (Slide(24, 6, 67 + up),)), 3, 2)
        return [*(step.moved(up) for step in half), slide, *(step.moved(up) for step in half)]

    assert not loops([*tune(0), *bars("a"), *tune(5), *bars("b")])


def test_a_phrase_goes_on_to_the_bar_line_if_most_of_its_places_do() -> None:
    """The third bar only starts the same."""
    start, end = [note(pitch, 24) for pitch in range(6)], [note(6, 24), note(7, 24)]
    whole = [*start, *end]
    steps = [*whole, note(20, BAR), *whole, note(21, BAR), *start, note(8, 24), note(9, 24)]
    assert [loop.body for loop in loops(steps)] == [tuple(whole)] * 2
