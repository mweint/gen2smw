from itertools import zip_longest

import pytest

from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.sample import Sample
from gen2smw.loops.folding import find_loops
from gen2smw.reading.vgm import Tags
from gen2smw.score.notation import FULL_GATE, Event, Score, Slide
from gen2smw.song_file.song_file import write_song_file

BAR = 192  # ticks


def song_file(*notes: tuple, gates: tuple[int, ...] = (), vibrato: tuple[float, float] | None = None) -> str:
    """The file of a song with one channel. Each note is its ticks, instrument, pitch and bends."""
    events, start = [], 0
    for (ticks, instrument, pitch, *slides), gate in zip_longest(notes, gates, fillvalue=FULL_GATE):
        lowered = any(slide.pitch < pitch for slide in slides)
        events.append(Event(start, ticks, gate, instrument, pitch, tuple(slides), lowered))
        start += ticks
    score = Score(BAR, start // BAR, 60, {0: events})
    names = ["one", "two"][:1 + max(event.instrument for event in events)]
    instruments = [Instrument(Sample(b"", 32000, 200, 0), 0x0400, 0, vibrato=vibrato)] * len(names)
    return write_song_file(Tags("Title", "Game", "Author"), "folder", score, find_loops(score), instruments, names)


def channel(*notes: tuple, gates: tuple[int, ...] = ()) -> list[str]:
    """The lines with notes."""
    return song_file(*notes, gates=gates).split(" /\n")[1].split("\n")[1:-1]


def test_header_names_the_song_and_its_samples() -> None:
    text = song_file((192, 0, 60), (192, 1, 60))
    assert text.startswith('#amk 2\n\n#path "folder"\n')
    for line in ('#title   "Title"', '#game    "Game"', '#author  "Author"', '"one.brr" $FF $E0 $B8 $04 $00 ; @30'):
        assert f"    {line}\n" in text


def test_a_line_is_a_bar_and_a_note_only_says_what_changes() -> None:
    notes = [(48, 0, 60), (48, 0, 62), (96, 1, 72), (96, 0, 72), (96, 0, 48)]
    assert channel(*notes) == ["one c d two c2", "one >c2 o3 c2"]  # "two" also sets its octave


def test_a_shorter_note_gets_its_own_q() -> None:
    notes = [(48, 0, 60), (48, 0, 62), (48, 0, 64), (48, 0, 65)]
    assert channel(*notes, gates=(7, 3, 3)) == ["c q3f d e q7f f"]


def test_a_phrase_is_written_once_and_then_played_by_its_number() -> None:
    phrase = [(48, 0, pitch) for pitch in (60, 62, 64, 72)]
    assert channel(*phrase, (192, 0, 74), *phrase, (192, 0, 48)) == ["(00)[o4 c d e >c]", "o5 d1", "(00)", "o3 c1"]


def test_a_phrase_says_its_octave_even_if_that_is_the_lowest() -> None:
    phrase = [(48, 0, pitch) for pitch in (24, 26, 28, 36)]
    assert channel(*phrase, (192, 0, 74), *phrase, (192, 0, 48))[0] == "(00)[o1 c d e >c]"


def test_an_instrument_is_named_again_after_a_phrase_that_changes_it() -> None:
    phrase = [(48, 0, 60), (48, 1, 60), (48, 0, 62), (48, 1, 62)]
    lines = channel(*phrase, (192, 0, 64), *phrase, (192, 0, 65))
    assert lines == ["(00)[one c two c one d two d]", "one e1", "(00)", "one f1"]


def test_a_bend_goes_back_to_the_note() -> None:
    bend = Slide(48, 0, 60.5), Slide(96, 0, 60)
    assert channel((192, 0, 60, *bend)) == ["c $EE$80 ^ $EE$00 ^2"]


def test_a_note_can_only_bend_down_between_bend_and_unbend() -> None:
    """$EE only goes up, so `bend` tunes a semitone down and $FF is the note itself."""
    down = Slide(48, 0, 59.5), Slide(96, 0, 60)
    text = song_file((192, 0, 60, *down), (192, 1, 60))
    assert "bend c $EE$80 ^ $EE$FF ^2 unbend" in text
    assert '"bend   = $FA$02$FF $EE$FF"' in text
    assert '"unbend = $FA$02$00 $EE$00"' in text


def test_a_slide_waits_until_it_starts() -> None:
    assert channel((96, 0, 60, Slide(48, 12, 62)), (96, 0, 60)) == ["c2 $DD$30$0Cd c2"]


@pytest.mark.parametrize(("ticks", "text"), [(84, "4.."), (180, "2..."), (108, "2^16"), (64, "3")])
def test_a_length_has_as_few_ties_as_it_can(ticks: int, text: str) -> None:
    lines = channel((ticks, 0, 60), (BAR - ticks, 0, 62), (192, 0, 64))
    assert lines[0].split(" ")[0] == f"c{text}"


def test_vibrato_starts_after_half_a_turn() -> None:
    """At this tempo a turn at 6 Hz takes 19.9 ticks. Depth is in 256ths of a semitone."""
    waits, speed, depth = 10, round(256 / 19.9), round(256 * 0.2)
    assert f"q7f $DE${waits:02X}${speed:02X}${depth:02X}" in song_file((192, 0, 60), vibrato=(6.0, 20.0))
