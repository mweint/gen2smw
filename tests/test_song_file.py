import re
from dataclasses import replace
from itertools import accumulate, zip_longest

import pytest

from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.sample import Sample
from gen2smw.instruments.slides import Slide
from gen2smw.instruments.tremolo import Tremolo
from gen2smw.loops.folding import find_loops
from gen2smw.loops.steps import Loop, Step
from gen2smw.reading.vgm import Tags
from gen2smw.reading.vibrato import Vibrato
from gen2smw.reading.ym2612 import Speakers
from gen2smw.score.notation import FULL_GATE, Event, Score, SideChange, Swell, TempoChange, VibratoChange
from gen2smw.score.notation import Slide as Bend
from gen2smw.score.volumes import share_instruments
from gen2smw.song_file import channels
from gen2smw.song_file.by_tempo import split_by_tempo
from gen2smw.song_file.lines import put_in_brackets
from gen2smw.song_file.size import song_bytes
from gen2smw.song_file.song_file import write_song_file

BAR = 192  # ticks
ONE, TWO = (Instrument(Sample(data, 32000, 200, 0), 0x0400, 0) for data in (b"1", b"2"))


@pytest.fixture(autouse=True)
def names(monkeypatch: pytest.MonkeyPatch) -> None:
    """These songs are so short that they wouldn't get any."""
    monkeypatch.setattr(channels, "SPELLED_OUT", 0)


def test_an_instrument_that_is_set_once_has_no_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(channels, "SPELLED_OUT", 1)
    text = song_file((96, 0, 60), (96, 0, 60), (192, 1, 60), gates=(4,))
    assert "Instruments" not in text
    assert text.endswith("#0 o4 l16 /\n\n@30 v200 q4f c2 q7f c2\n@31 v200 c1\n")
    assert '"one = @30 v200 ' in song_file((96, 0, 60), (96, 1, 60), (96, 0, 60), (96, 1, 72))


def song_file(*notes: tuple, gates: tuple[int, ...] = (), skips: tuple[range, ...] = (), loop: int | None = 0,
              held: int = 0, sounds: tuple[tuple[str, Instrument], ...] = (("one", ONE), ("two", TWO))) -> str:
    """The file of a song with one channel. Each note is its ticks, instrument, pitch and bends.

    `loop` is a tick, and `held` is for how many the last note goes on after it.
    """
    events, start = [], 0
    for (ticks, instrument, pitch, *slides), gate in zip_longest(notes, gates, fillvalue=FULL_GATE):
        start += sum(len(skip) for skip in skips if skip.start == start)
        lowered = any(slide.pitch < pitch for slide in slides)
        events.append(Event(start, ticks, gate, instrument, pitch, tuple(slides), lowered))
        start += ticks
    score = Score(BAR, BAR // 4, -((held - start) // BAR), 60, {0: events}, skips, loop)
    names, instruments = map(list, zip(*sounds[:1 + max(event.instrument for event in events)]))
    return write_song_file(Tags("Title", "Game", "Author"), "folder", score, find_loops(score), instruments, names)


def channel(*notes: tuple, gates: tuple[int, ...] = (), skips: tuple[range, ...] = ()) -> list[str]:
    """The lines with notes."""
    return song_file(*notes, gates=gates, skips=skips).split(" /\n")[1].split("\n")[1:-1]


def with_volumes(*notes: tuple[int, int, int]) -> list[str]:
    """The lines of a song with one instrument. Each note is its ticks, pitch and volume."""
    starts = accumulate((ticks for ticks, _, _ in notes), initial=0)
    events = [Event(start, ticks, FULL_GATE, 0, pitch, volume=volume)
              for start, (ticks, pitch, volume) in zip(starts, notes)]
    score = Score(BAR, BAR // 4, sum(ticks for ticks, _, _ in notes) // BAR, 60, {0: events})
    return write_song_file(Tags(), "folder", score, find_loops(score), [ONE], ["one"]).splitlines()


def test_notes_share_an_instrument_that_only_differs_in_volume() -> None:
    loud, soft = (replace(ONE, sample=replace(ONE.sample, volume=volume)) for volume in (200, 50))
    score = Score(BAR, BAR // 4, 1, 60, {0: [Event(48 * number, 48, FULL_GATE, number, 60) for number in range(3)]})
    shared, instruments, numbers = share_instruments(score, [soft, TWO, loud])
    assert (instruments, numbers) == ([loud, TWO], [0, 1, 0])
    assert [(event.instrument, event.volume) for event in shared.channels[0]] == [(0, 50), (1, None), (0, 200)]


def test_notes_share_an_instrument_that_only_differs_in_vibrato() -> None:
    """A note that slides far has none, because AddmusicK would play the slide wrong."""
    trembling = replace(ONE, vibrato=Vibrato(6.0, 20.0, 0.5 / 6.0))
    notes = [Event(0, 96, FULL_GATE, 0, 60), Event(96, 48, FULL_GATE, 1, 62), Event(144, 48, FULL_GATE, 1, 64, (Bend(24, 12, 67),))]
    shared, instruments, _ = share_instruments(Score(BAR, BAR // 4, 1, 60, {0: notes}), [ONE, trembling])
    assert instruments == [ONE]
    assert [event.vibrato for event in shared.channels[0]] == [None, VibratoChange(10, 6.0, 20.0), None]
    text = write_song_file(Tags(), "folder", shared, find_loops(shared), instruments, ["one"])
    assert "\nc2 $DE$0A$0D$33 d4 $DF e4 $DD$18$0Cg\n" in text


def test_the_octave_is_clear_after_an_instrument_that_sets_its_own() -> None:
    """The name of the second one sets o5. The first has another octave each time, so its name doesn't."""
    notes = [(24, 0, 60), (24, 1, 72), (24, 0, 74), (24, 1, 72), (24, 0, 48), (24, 1, 72), (24, 0, 60), (24, 1, 72)]
    assert channel(*notes) == ["one o4 c two c one o5 d two c one o3 c two c one o4 c two c"]


def test_a_channel_on_one_side_sets_that_only_once() -> None:
    left, right = (replace(ONE, speakers=speakers) for speakers in (Speakers.LEFT, Speakers.RIGHT))
    text = song_file((96, 0, 60), (96, 1, 60), sounds=(("one", left), ("two", replace(TWO, speakers=Speakers.LEFT))))
    assert "#0 y20 o4 l16 /\n\none c2 two c2\n" in text
    text = song_file((96, 0, 60), (96, 1, 60), sounds=(("one", left), ("two", right)))
    assert '"oneL = @30 v159 y20"\n"twoR = @30 v159 y0"\n' in text


def test_header_names_the_song_and_its_samples() -> None:
    text = song_file((192, 0, 60), (192, 1, 60))
    assert text.startswith('#amk 2\n\n#path "folder"\n')
    for line in ('#title   "Title"', '#game    "Game"', '#author  "Author"', '"one.brr" $FF $E0 $B8 $04 $00 ; @30'):
        assert f"    {line}\n" in text


def test_a_line_is_a_bar_and_a_note_only_says_what_changes() -> None:
    notes = [(48, 0, 60), (48, 0, 62), (96, 1, 72), (96, 0, 72), (96, 0, 48)]
    assert channel(*notes) == ["one o4 c d two c2", "one o5 c2 o3 c2"]  # "two" also sets its octave


def test_a_phrase_that_names_its_drum_also_turns_off_the_vibrato_of_what_is_before_it() -> None:
    drum, vibrating = replace(TWO, has_one_pitch=True), replace(ONE, vibrato=Vibrato(6.0, 20.0, 0.0))
    phrase = [(96, 1, 60), (48, 1, 60), (48, 1, 60)]
    text = song_file((144, 0, 60), (48, 1, 60), *phrase, (192, 2, 64), *phrase, (192, 0, 65),
                     sounds=(("one", ONE), ("drum", drum), ("two", vibrating)))
    assert "\n(00)[drum c2 c c]\ntwo e1\n(00)\n" in text and '"drum = @31 v200 $DF"\n' in text


def test_an_instrument_has_a_name_for_each_speaker() -> None:
    """The one in a single speaker has a lower v, because AddmusicK makes a sound louder when it moves it there."""
    left = replace(ONE, speakers=Speakers.LEFT)
    text = song_file((96, 0, 60), (96, 1, 60), sounds=(("one", ONE), ("one", left)))
    assert '"one  = @30 v200 y10"\n"oneL = @30 v159 y20"\n' in text


def test_a_bend_that_is_too_long_for_a_line_does_not_break_up_the_rest_of_the_bar() -> None:
    bend = tuple(Bend(3 * step, 1, 60 + step) for step in range(1, 16))
    first, start, *more, last = channel((24, 0, 60), (24, 0, 62), (48, 0, 60, *bend), (48, 0, 64), (48, 0, 65))
    assert (first, last) == ("c d", "<e4 f4")
    assert more
    assert all(line.startswith("^") for line in more)
    assert max(map(len, [start, *more])) <= 130


def test_a_shorter_note_gets_its_own_q() -> None:
    notes = [(48, 0, 60), (48, 0, 62), (48, 0, 64), (48, 0, 65)]
    assert channel(*notes, gates=(7, 3, 3)) == ["c q3f d e q7f f"]


@pytest.mark.parametrize("rest, lines", [(0, ["c2 r2", "r2 c2"]), (192, ["c2 r1", "c2"])])
def test_a_rest_that_a_note_rings_in_is_not_split_at_the_bar_line(rest: int, lines: list[str]) -> None:
    events = [Event(0, 96, FULL_GATE, 0, 60, rest=rest), Event(288, 96, FULL_GATE, 0, 60)]
    score = Score(BAR, BAR // 4, 2, 60, {0: events})
    text = write_song_file(Tags(), "folder", score, find_loops(score), [ONE], ["one"])
    assert text.split(" /\n\n")[1].splitlines() == lines


def test_a_phrase_is_written_once_and_then_played_by_its_number() -> None:
    phrase = [(48, 0, pitch) for pitch in (60, 62, 64, 72)]
    assert channel(*phrase, (192, 0, 74), *phrase, (192, 0, 48)) == ["(00)[o4 c d e >c]", "d1", "(00)", "o3 c1"]


def test_a_phrase_says_which_octave_it_starts_in() -> None:
    """It can be played after a note in another octave. The lowest octave is o1."""
    phrase = [(48, 0, pitch) for pitch in (24, 26, 28, 29)]
    assert channel(*phrase, (192, 0, 74), *phrase, (192, 0, 48)) == ["(00)[o1 c d e f]", "o5 d1", "(00)", "o3 c1"]


def test_an_instrument_is_named_again_after_a_phrase_that_changes_it() -> None:
    phrase = [(48, 0, 60), (48, 1, 60), (48, 0, 62), (48, 1, 62)]
    lines = channel(*phrase, (192, 0, 64), *phrase, (192, 0, 65))
    assert lines == ["(00)[one c two c one d two d]", "one e1", "(00)", "one f1"]


def test_a_phrase_that_is_played_twice_in_a_row_names_the_instrument_it_starts_with() -> None:
    """The second time, the one it ends with is set."""
    phrase = [(48, 0, 60), (48, 0, 62), (48, 1, 60), (48, 1, 62)]
    lines = channel((192, 0, 64), *phrase, (192, 0, 65), *phrase, *phrase, (192, 0, 67))
    assert lines == ["one e1", "(00)[one c d two c d]", "one f1", "(00)2", "one g1"]


def test_a_bend_goes_back_to_the_note() -> None:
    bend = Bend(48, 0, 60.5), Bend(96, 0, 60)
    assert channel((192, 0, 60, *bend)) == ["c $EE$80 ^ $EE$00 ^2"]


def test_two_notes_with_the_same_bend_only_set_it_once() -> None:
    notes = [(48, 0, 60), (48, 0, 60.5), (48, 0, 62.5), (48, 0, 60)]
    assert channel(*notes, (192, 0, 60)) == ["c $EE$80 c d $EE$00 c", "c1"]


def test_a_note_can_only_bend_down_between_bend_and_unbend() -> None:
    """$EE only goes up, so `bend` tunes a semitone down and $FF is the note itself."""
    down = Bend(48, 0, 59.5), Bend(96, 0, 60)
    text = song_file((192, 0, 60, *down), (192, 1, 60))
    assert "bend $EE$FF c $EE$80 ^ $EE$FF ^2 unbend" in text
    assert '"bend   = $FA$02$FF"' in text
    assert '"unbend = $FA$02$00 $EE$00"' in text


def test_a_note_that_bends_down_before_its_vibrato_starts_goes_to_the_note_you_hear() -> None:
    """A $DD to the same note lets $EE bend it that soon. It isn't lowered by `bend`."""
    down = Bend(6, 0, 59.5, early=True)
    comment, line = channel((48, 0, 60, down), (144, 0, 60))
    assert comment.startswith("; $DD$00$01: ")
    assert line == "bend $EE$FF c32 $EE$80 ^8.. $DD$00$01<b unbend >c2."


def test_the_silence_after_a_note_that_is_held_into_a_bar_stays_on_its_line() -> None:
    events = [Event(0, 168, FULL_GATE, 0, 60), Event(168, 48, FULL_GATE, 0, 62), Event(5 * BAR, BAR, FULL_GATE, 0, 64)]
    score = Score(BAR, BAR // 4, 6, 60, {0: events}, (), 0)
    text = write_song_file(Tags(), "folder", score, find_loops(score), [ONE], ["one"])
    assert "c2.. d r2..\n" in text


def test_a_slide_waits_until_it_starts() -> None:
    assert channel((96, 0, 60, Bend(48, 12, 62)), (96, 0, 60)) == ["c2 $DD$30$0Cd c2"]


@pytest.mark.parametrize(("ticks", "text"), [(84, "4.."), (180, "2..."), (108, "2^16"), (64, "=64"), (186, "=186"),
                                             (372, "1...^16"), (384, "1^1")])
def test_a_length_has_as_few_ties_and_dots_as_it_can(ticks: int, text: str) -> None:
    lines = channel((ticks, 0, 60), (2 * BAR - ticks or BAR, 0, 62), (192, 0, 64))
    assert lines[0].split(" ")[0] == f"c{text}"


def test_three_notes_in_a_row_make_a_triplet() -> None:
    assert channel(*((16, 0, pitch) for pitch in (60, 62, 64)), (144, 0, 60)) == ["c12 d12 e12 c2."]


def test_a_double_loop_of_a_phrase_can_go_over_a_bar_line() -> None:
    def note(ticks: int, pitch: int) -> Step:
        return Step(ticks, Event(0, ticks, FULL_GATE, 0, pitch), 1, 1)

    body = tuple(note(24, pitch) for pitch in (60, 62, 64, 65))
    phrase, doubled = Loop(body, 1, is_double=False, is_phrase=True), Loop(body, 3, is_double=True)
    parts = phrase, note(192, 67), phrase, note(96, 67), doubled
    score = Score(BAR, BAR // 4, 4, 60, {})
    instruments = [Instrument(Sample(b"", 32000, 200, 0), 0x0400, 0)]
    assert "[[c d e f]]3" in write_song_file(Tags(), "folder", score, [parts], instruments, ["one"])


def test_an_empty_line_does_not_cut_a_phrase_of_three_bars_in_two() -> None:
    """In Buttville: The Descent, bars 12 to 14 have a rhythm of their own."""
    quarters = [[(48, 0, pitch), (48, 0, pitch), (96, 0, pitch + 2)] for pitch in (60, 62, 64)]
    others = [[(192, 0, 60)], [(96, 0, 62), (96, 0, 64)], [(48, 0, 65), (144, 0, 67)]]
    after = [[(144, 0, 60), (48, 0, 62)], [(192, 0, 64)]]
    lines = channel(*(note for bar in (*others, *quarters, *after) for note in bar))
    assert [index for index, line in enumerate(lines) if not line] == [3, 7]


def test_a_phrase_that_is_new_stays_whole_across_a_bar_line() -> None:
    """In Buttville: The Descent, a phrase of half a bar comes nine times from the middle of a bar."""
    half = [(12, 0, pitch) for pitch in (60, 62, 64, 65, 67, 65, 64, 62)]
    others = [(96, 0, pitch) for pitch in (67, 69, 72, 71, 74)]
    lines = channel(others[0], *half * 5, others[1], *half, *others[2:4], *half * 3, others[4])
    assert lines[0] == "g2 (00)[o4 c d e f g f e d]5"


@pytest.mark.parametrize(("lines", "text"), [
    (["c d"], ["[[c d]]2"]), (["(00) c"], ["[[ (00) c ]]2"]), (["c (00)"], ["[[ c (00) ]]2"]),
])
def test_brackets_around_a_loop_have_a_space_on_both_sides(lines: list[str], text: list[str]) -> None:
    assert put_in_brackets(lines, "[[", "]]2") == text


def test_a_bar_that_starts_late_begins_with_its_rest() -> None:
    """The name of an instrument comes before a rest that is that short."""
    events = [Event(0, 189, FULL_GATE, 0, 60), Event(195, 189, FULL_GATE, 1, 62)]
    score = Score(BAR, BAR // 4, 2, 60, {0: events}, (), 0)
    text = write_song_file(Tags(), "folder", score, find_loops(score), [ONE, TWO], ["one", "two"])
    assert text.endswith("\none c=189 r=3\ntwo r=3 d=189\n")


def test_a_pickup_is_on_its_own_line() -> None:
    notes = [(48, 0, 60), *[(192, 0, 62)] * 2, (144, 0, 64)]
    skips = range(4 * BAR - 48), range(7 * BAR - 48, 7 * BAR)
    assert channel(*notes, skips=skips) == ["c", "", "d1", "d1", "e2."]


def test_vibrato_starts_after_half_a_turn() -> None:
    """At this tempo a turn at 6 Hz takes 19.9 ticks. Depth is in 256ths of a semitone."""
    waits, speed, depth = 10, round(256 / 19.9), round(256 * 0.2)
    vibrating = replace(ONE, vibrato=Vibrato(6.0, 20.0, 0.5 / 6.0))
    text = song_file((192, 0, 60), sounds=(("one", vibrating),))
    assert f"@30 v200 o4 $DE${waits:02X}${speed:02X}${depth:02X}" in text


def text_in_tempos(notes: dict[int, list[Event]], *tempos: tuple[int, int], bars: int = 2, loop: int | None = 0,
                   instrument: Instrument = ONE) -> str:
    """The text of a song that changes its tempo. The first one is 60."""
    score = Score(BAR, BAR // 4, bars, 60, notes, loop=loop, tempo_changes=tuple(TempoChange(*each) for each in tempos))
    score, instruments, names = split_by_tempo(score, [instrument], ["one"])
    return write_song_file(Tags(), "folder", score, find_loops(score), instruments, names)


def test_an_instrument_has_a_name_for_each_tempo() -> None:
    """Its vibrato is as fast as before, but AddmusicK counts it in ticks. One channel sets the tempo for all."""
    vibrating = replace(ONE, vibrato=Vibrato(6.0, 20.0, 0.5 / 6.0))
    notes = {channel: [Event(0, BAR, FULL_GATE, 0, pitch), Event(BAR, BAR, FULL_GATE, 0, pitch + 2)]
             for channel, pitch in enumerate((60, 65))}
    text = text_in_tempos(notes, (0, 60), (BAR, 45), instrument=vibrating)
    assert "; T45: the same instrument, for that tempo\n" in text
    assert '"one    = @30 v200 $DE$0A$0D$33"\n"oneT45 = @30 v200 $DE$07$11$33"\n' in text
    assert "#0 o4 l16 /\n\nt60 one c1\nt45 oneT45 d1\n" in text
    assert "#1 o4 l16 /\n\none f1\noneT45 g1\n" in text


def test_an_instrument_keeps_its_name_if_nothing_in_it_counts_ticks() -> None:
    notes = {0: [Event(0, BAR, FULL_GATE, 0, 60), Event(BAR, BAR, FULL_GATE, 0, 60)]}
    text = text_in_tempos(notes, (0, 60), (BAR, 45))
    assert "#0 one l16 /\n\nt60 c1\nt45 c1\n" in text
    assert "for that tempo" not in text


def test_volume_slides_and_tremolo_are_as_long_in_every_tempo() -> None:
    swelling = replace(ONE, slides=(Slide(0.0, 0.0, 0.5), Slide(0.0, 0.8, 1.0)), tremolo=Tremolo(6.0, 64, 0.5))
    notes = {0: [Event(0, BAR, FULL_GATE, 0, 60), Event(BAR, BAR, FULL_GATE, 0, 60)]}
    text = text_in_tempos(notes, (0, 60), (BAR, 45), instrument=swelling)
    # 0.8 s are 95.3 ticks of 8.39 ms or 71.9 of 11.13 ms.
    assert "(!800)[v100 $E8$5F$C8]\n(!801)[v100 $E8$48$C8]\n" in text
    assert '$E5$3D$0D$40 (!800,-1)"\n' in text
    assert '$E5$2E$11$40 (!801,-1)"\n' in text


def test_a_note_that_is_held_into_another_tempo_goes_on_as_before() -> None:
    """Its vibrato has started, so it keeps its wait. The slide of the volume has 0.4 s left, which are 36 ticks."""
    vibrating = replace(ONE, vibrato=Vibrato(6.0, 20.0, 0.5 / 6.0), tremolo=Tremolo(6.0, 64, 0.0),
                        slides=(Slide(0.0, 0.0, 0.5), Slide(0.0, 0.8, 1.0)))
    held = Event(0, 96, FULL_GATE, 0, 60, tempos=(TempoChange(48, 45),))
    notes = {0: [held, Event(96, 96, FULL_GATE, 0, 60)], 1: [Event(48, 144, FULL_GATE, 0, 60)]}
    text = text_in_tempos(notes, (48, 45), bars=1, loop=None, instrument=vibrating)
    assert "\noneT60 c $DE$0A$11$33 $E5$01$11$40 $E8$24$C8 ^ one c2\n" in text


def test_a_tempo_can_change_in_a_rest() -> None:
    held, later = Event(0, BAR, FULL_GATE, 0, 60), Event(BAR, BAR, FULL_GATE, 0, 60)
    text = text_in_tempos({0: [held, later], 1: [later]}, (48, 45), loop=None)
    assert "#0 one l16\n\nc1\nc1\n" in text
    assert "#1 one l16\n\nr4 t45 r2.\nc1\n" in text


def test_a_tempo_can_change_in_a_held_note() -> None:
    """AddmusicK only cuts off a part of what comes after the last tie, so that's in the note that isn't cut short."""
    short, held = Event(0, 96, 3, 0, 62), Event(0, 96, FULL_GATE, 0, 60)
    text = text_in_tempos({0: [short], 1: [held]}, (48, 45), bars=1, loop=None)
    assert "\nd2 r2\n" in text
    assert "\nc t45 ^ r2\n" in text


def test_a_tempo_can_change_in_the_intro_and_in_the_loop() -> None:
    notes = {0: [Event(BAR * number, BAR, FULL_GATE, 0, 60 + 2 * (number % 2)) for number in range(4)]}
    text = text_in_tempos(notes, (BAR, 50), (2 * BAR, 60), (3 * BAR, 45), bars=4, loop=2 * BAR)
    assert text.endswith("\nc1\nt50 d1\n\n/\n\nt60 c1\nt45 d1\n")


def test_a_note_is_held_into_a_loop_that_starts_new_bars() -> None:
    """The intro ends after a quarter of its second bar. The rest of that bar is left out, and the note goes on."""
    held, looped = Event(BAR, 96, FULL_GATE, 0, 62), Event(2 * BAR + 48, 144, FULL_GATE, 0, 64)
    score = Score(BAR, BAR // 4, 3, 60, {0: [Event(0, BAR, FULL_GATE, 0, 60), held, looped]},
                  (range(BAR + 48, 2 * BAR),), 2 * BAR, (TempoChange(2 * BAR, 45),))
    text = write_song_file(Tags(), "folder", score, find_loops(score), [ONE], ["one"])
    assert text.endswith("#0 one l4\n\nc1\nd\n\n/\n\nt45 ^ e2.\n")


def test_a_note_can_bend_after_the_song_has_looped() -> None:
    held = Event(96, 192, FULL_GATE, 0, 60, (Bend(48, 24, 62), Bend(144, 24, 72)))
    text = text_in_tempos({0: [Event(48, 48, FULL_GATE, 0, 67), held]}, bars=1)
    assert text.endswith("#0 one l4 legato /\n\nlegato ^ ^4 $DD$00$18>c <g legato c2 $DD$30$18d\n")


def test_a_vibrato_can_swing_around_another_pitch_than_the_note() -> None:
    """The instruments that share its channel set their own tuning back."""
    vibrating = replace(TWO, vibrato=Vibrato(6.0, 20.0, 0.0, center=25.0))
    text = song_file((96, 0, 60), (96, 1, 60.25), sounds=(("one", ONE), ("two", vibrating)))
    assert '"one = @30 v200 $EE$00 $DF"\n"two = @31 v200 $EE$40 $DE$00$0D$33"\n' in text
    assert "\none c2 two c2\n" in text


def test_a_vibrato_can_start_and_change_within_a_note() -> None:
    """After the first one has started, the others need its wait, or AddmusicK would count again."""
    first, second, off = VibratoChange(24, 6.0, 20.0), VibratoChange(96, 6.0, 40.0), VibratoChange(144, 0, 0)
    held = Event(0, 192, FULL_GATE, 0, 60, vibrato=first, vibrato_changes=(second, off))
    score = Score(BAR, BAR // 4, 2, 60, {0: [held, Event(192, 192, FULL_GATE, 0, 60)]})
    text = write_song_file(Tags(), "folder", score, find_loops(score), [ONE], ["one"])
    assert '"one = @30 v200 o4 $DE$18$0D$33"\n' in text
    assert "one c2 $DE$18$0D$66 ^ $DE$18$00$01 ^\n$DF c1\n" in text


def test_a_name_only_sets_a_vibrato_that_all_notes_after_it_have(monkeypatch: pytest.MonkeyPatch) -> None:
    """AddmusicK would need time for both of them if a note set another one right after the name."""
    soon, late = VibratoChange(24, 6.0, 20.0), VibratoChange(96, 6.0, 20.0)

    def song(*vibratos: VibratoChange) -> str:
        """Notes of an instrument that has its own vibrato, each with another instrument after it."""
        events = [event for number, vibrato in enumerate(vibratos)
                  for event in (Event(384 * number, 192, FULL_GATE, 0, 60, vibrato=vibrato),
                                Event(384 * number + 192, 192, FULL_GATE, 1, 60))]
        score = Score(BAR, BAR // 4, len(events), 60, {0: events})
        vibrating = replace(ONE, vibrato=Vibrato(6.0, 20.0, 0.0))
        return write_song_file(Tags(), "folder", score, find_loops(score), [vibrating, TWO], ["one", "two"])

    text = song(late, late, late)
    assert '"one = @30 v200 $DE$60$0D$33"\n' in text and "\none c1\n" in text
    text = song(soon, late, soon)
    assert '"one = @30 v200"\n' in text and "one $DE$18$0D$33 c1\n" in text and "one $DE$60$0D$33 c1\n" in text

    monkeypatch.setattr(channels, "SPELLED_OUT", 1)
    assert song(late).split(" /\n\n")[1] == "@30 v200 $DE$60$0D$33 c1\n@31 v200 $DF c1\n"


def test_a_slide_does_not_wait_if_the_vibrato_stops_when_it_starts() -> None:
    """AddmusicK only reads the $DD ahead if it comes right after the note."""
    held = Event(0, 96, FULL_GATE, 0, 60, (Bend(48, 24, 62),), vibrato_changes=(VibratoChange(48, 0, 0),))
    vibrating = replace(ONE, vibrato=Vibrato(6.0, 20.0, 0.0))
    score = Score(BAR, BAR // 4, 1, 60, {0: [held, Event(96, 96, FULL_GATE, 0, 60)]})
    text = write_song_file(Tags(), "folder", score, find_loops(score), [vibrating], ["one"])
    assert "\nc $DF ^4 $DD$00$18d $DE$00$0D$33 c2\n" in text


def test_a_vibrato_can_change_after_the_song_has_looped() -> None:
    held = Event(192, 288, FULL_GATE, 0, 60, vibrato_changes=(VibratoChange(96, 6.0, 20.0), VibratoChange(240, 0, 0)))
    score = Score(BAR, BAR // 4, 2, 60, {0: [Event(96, 96, FULL_GATE, 0, 62), held]})
    text = write_song_file(Tags(), "folder", score, find_loops(score), [ONE], ["one"])
    assert text.endswith("\nlegato ^4 $DE$00$00$01 ^4 one d2\nlegato c2 $DE$00$0D$33 ^2\n")


def changing(*events: Event, bars: int = 2) -> str:
    """The file of a song with these notes, which change while they're held."""
    score = Score(BAR, BAR // 4, bars, 60, {0: [*events]})
    return write_song_file(Tags(), "folder", score, find_loops(score), [ONE], ["one"])


def test_a_note_can_get_louder_and_softer() -> None:
    held = Event(0, 192, FULL_GATE, 0, 60, volume=200, swells=(Swell(0, 48, 100), Swell(96, 0, 150)))
    text = changing(held, Event(192, 192, FULL_GATE, 0, 60, volume=200))
    assert text.endswith("\n$E8$30$64 c2 v150 ^2\nv200 c1\n")


def test_a_note_can_go_to_other_speakers_and_the_next_one_is_back() -> None:
    held = Event(0, 192, FULL_GATE, 0, 60, sides=(SideChange(48, Speakers.LEFT), SideChange(96, Speakers.RIGHT)))
    assert changing(held, Event(192, 192, FULL_GATE, 0, 60)).endswith("\nc y20 ^ y0 ^2 y10\nc1\n")


def test_a_note_that_is_held_into_the_loop_can_change_there() -> None:
    held = Event(192, 288, FULL_GATE, 0, 60, volume=200, swells=(Swell(240, 0, 100),), sides=(
        SideChange(240, Speakers.LEFT),))
    text = changing(Event(96, 96, FULL_GATE, 0, 62, volume=200), held)
    assert text.endswith("\nlegato ^4 y20 v100 ^4 y10 v200 d2\nlegato c1\n")


def test_an_instrument_that_fades_when_let_go_has_two_codes() -> None:
    """One changes its envelope at the end of each note, and the other one restores it. The rest turn them off."""
    ringing = replace(ONE, release=17)
    text = song_file((96, 0, 60), (96, 1, 60), sounds=(("one", ringing), ("two", TWO)))
    assert "\n(!800)[$F4$09]\n" in text and "\n(!801)[$ED$7F$F1]\n" in text
    assert '"one = @30 v200 (!800,-1) (!801,3)"\n"two = @31 v200 (!800,0)"\n' in text


def test_an_instrument_that_swells_slides_from_a_quieter_start() -> None:
    """The second slide starts a while after the note. A neighbor stops the slides."""
    swelling = replace(ONE, slides=(Slide(0, 0, 0.5), Slide(0, 1, 1), Slide(2, 1, 0.25)))
    text = song_file((96, 0, 60), (96, 1, 60), sounds=(("one", swelling), ("two", TWO)))
    assert "\n(!800)[v100 $E8$77$C8]\n" in text and "\n(!801)[$E8$77$32]\n" in text
    assert '"one = @30 (!800,-1) (!801,1,=238)"\n"two = @31 $E8$01$C8 (!800,0)"\n' in text


def test_a_slide_that_starts_later_is_stopped_by_the_next_note() -> None:
    swelling = replace(ONE, slides=(Slide(0, 0, 0.5), Slide(1, 1, 1)))
    text = song_file((96, 0, 60), sounds=(("one", swelling),))
    assert "\n(!800)[$E8$01$64]\n" in text and "\n(!801)[$E8$77$C8]\n" in text
    assert '(!800,-1) (!801,1,=119)"\n' in text


def test_an_instrument_only_turns_off_what_the_one_before_it_leaves_on() -> None:
    swelling, ringing = replace(ONE, slides=(Slide(0, 0, 0.5), Slide(0, 1, 1))), replace(TWO, release=17)
    plain = Instrument(Sample(b"3", 32000, 200, 0), 0x0400, 0)
    text = song_file((96, 0, 60), (96, 1, 60), (96, 2, 60), (96, 2, 62), (192, 0, 60),
                     sounds=(("one", swelling), ("two", ringing), ("three", plain)))
    assert '"one   = @30 (!800,-1)"\n"two   = @31 $E8$01$C8 (!801,-1) (!802,3)"\n' in text
    text = song_file((96, 1, 60), (96, 0, 60), (96, 1, 60), (96, 2, 60),
                     sounds=(("one", swelling), ("two", ringing), ("three", plain)))
    assert '"one   = @30 (!800,7) (!800,-1)"\n' in text
    assert '"three = @32 v200 (!800,0)"\n' in text


def test_a_phrase_is_moved_with_a_command_and_the_channel_goes_back_after_it() -> None:
    def tune(start: int) -> list[tuple[int, int, int]]:
        return [(24, 0, start + pitch) for pitch in (0, 2, 4, 5, 7, 5, 4, 2)]

    text = song_file(*tune(60), (192, 0, 67), *tune(48), (192, 0, 69), loop=0)
    assert "(00)[" in text and "\n$FA$02$F4 (00) $FA$02$00\n" in text


def test_an_instrument_with_tremolo_turns_it_on_and_its_neighbor_off() -> None:
    trembling = replace(ONE, tremolo=Tremolo(4.0, 48, 0.1))
    text = song_file((96, 0, 60), (96, 1, 60), sounds=(("one", trembling), ("two", TWO)))
    assert '"one = @30 v200 $E5$0D$09$30"\n"two = @31 v200 $FD"\n' in text


def test_an_intro_is_apart_from_the_loop_but_shares_its_phrases() -> None:
    phrase = [(48, 0, pitch) for pitch in (60, 62, 64, 72)]
    text = song_file(*phrase, (192, 0, 74), *phrase, (192, 0, 48), loop=2 * BAR)
    assert text.endswith("#0 one l4\n\n(00)[o4 c d e >c]\nd1\n\n/\n\n(00)\no3 c1\n")


def test_a_note_that_is_held_into_the_loop_is_tied_there() -> None:
    """Without legato, AddmusicK lets go of every note at the end of the song."""
    text = song_file((BAR + 48, 0, 60), (144, 0, 62), (BAR + 48, 0, 60), loop=BAR, held=48)
    assert text.endswith("\nlegato c1\n\n/\n\nlegato ^4 d2.\nlegato c1\n")
    assert '"legato = $F4$01"' in text


def test_a_note_that_is_held_into_the_loop_keeps_its_gate_there() -> None:
    """AddmusicK starts a channel without an intro at q7f, also when it loops."""
    held = Event(96, 192, 5, 0, 60)
    text = text_in_tempos({0: [Event(48, 48, FULL_GATE, 0, 67), held]}, bars=1)
    assert text.endswith("#0 one l4 legato /\n\nlegato q5f ^2 q7f g legato q5f c2\n")


def test_a_bend_at_the_end_is_undone_where_the_song_loops() -> None:
    """When the first channel is at its end, AddmusicK doesn't read what comes after the last note of the others."""
    up, down = Bend(96, 0, 60.5), Bend(96, 0, 59.5)
    assert song_file((192, 0, 60), (192, 0, 60, up)).endswith("#0 one l16 / $EE$00\n\nc1\nc2 $EE$80 ^2\n")
    assert song_file((192, 0, 60), (192, 0, 60, down)).endswith("#0 one l16 / unbend\n\nc1\nbend $EE$FF c2 $EE$80 ^2\n")


def test_a_bend_that_is_held_into_the_loop_is_undone_there() -> None:
    text = song_file((192, 0, 60), (240, 0, 60, Bend(96, 0, 60.5)), loop=0, held=48)
    assert text.endswith("\nlegato ^4 $EE$00 c1\nlegato c2 $EE$80 ^2\n")


def test_a_note_that_is_held_into_the_loop_stays_out_of_a_phrase() -> None:
    """AddmusicK decides by what is written behind a phrase whether to let go of the note before it. Behind this one
    would be the tie of the held note, and the note with q4 before the phrase would sound for its whole length."""
    run = [(6, 0, pitch) for pitch in range(62, 78)]
    held = (96, 0, 79)
    text = song_file((48, 0, 60), *run, held, (96, 0, 48), (96, 0, 50), *run, held, gates=(4,), loop=192, held=48)
    notes = "d32 d+32 e32 f32 f+32 g32 g+32 a32 a+32 b32 >c32 c+32 d32 d+32 e32 f32"
    assert text.endswith(f"#0 one l4\n\nq4f c (00)[q7f o4 {notes}] legato g\n\n/\n\nlegato ^ o3 c2 d2\n(00) legato o5 g\n")


def test_a_song_that_ends_does_not_loop() -> None:
    text = song_file((192, 0, 60), (192, 0, 62), loop=None)
    assert "\n? ; play it once, without a loop\n" in text
    assert text.endswith("#0 one l16\n\nc1\nd1\n")


def test_a_song_counts_as_big_as_addmusick_makes_it() -> None:
    phrase = [(24, 0, 60), (24, 0, 62), (48, 1, 64), (96, 0, 60)]
    looped = [*phrase, *phrase, *((48, 1, pitch) for pitch in range(55, 59)), *phrase]
    assert [song_bytes(song_file(*notes)) for notes in (phrase, looped)] == [85, 104]


def test_an_instrument_with_several_volumes_sets_the_usual_one_and_the_others_are_in_the_line() -> None:
    notes = [(48, pitch, volume) for pitch, volume in ((60, 100), (62, 100), (64, 80), (65, 100))]
    lines = with_volumes(*notes, (192, 67, 80))
    assert '"one = @30 v100 o4"' in lines
    assert lines[-2:] == ["v100 c d v80 e v100 f", "v80 g1"]  # at the start, the song can come from its end


def test_a_phrase_only_sets_its_volume_if_it_can_be_another_one_before_it() -> None:
    phrase = [(48, pitch, 100) for pitch in (60, 62, 64, 72)]
    same = with_volumes((192, 72, 100), *phrase, (192, 74, 100), *phrase)
    assert same[-4:] == ["c1", "(00)[o4 c d e >c]", "d1", "(00)"]
    other = with_volumes((192, 72, 100), *phrase, (192, 74, 80), *phrase)
    assert other[-4:] == ["c1", "(00)[v100 o4 c d e >c]", "v80 d1", "(00)"]


def test_what_a_short_loop_starts_and_ends_with_is_only_set_before_it() -> None:
    notes = [(192, 1, 60), (192, 0, 60), (192, 1, 62), (192, 0, 62), (192, 1, 64), *[(24, 0, 60)] * 8]
    lines = channel(*notes, gates=(7, 7, 7, 7, 7, *[3] * 8))
    assert (lines[1], lines[-1]) == ("one c1", "one q3f [[c]]8")


def test_an_odd_command_is_explained_next_to_its_name() -> None:
    text = song_file((192, 0, 60, Bend(48, 0, 59.5), Bend(96, 0, 60)), (192, 0, 60))
    assert '"unbend = $FA$02$00 $EE$00" ; back to normal\n' in text


def test_a_sound_that_v_cannot_make_loud_enough_is_amplified() -> None:
    """AddmusicK squares v, so 1.2 times as much is 1.44 times as loud. A neighbor isn't amplified."""
    loud = replace(ONE, sample=replace(ONE.sample, volume=306))
    text = song_file((96, 0, 60), (96, 1, 60), sounds=(("one", loud), ("two", TWO)))
    assert '"one = @30 v255 $FA$03$71"\n"two = @31 v200 $FA$03$00"\n' in text


def busy_song(tempo: int, channels: int, notes: int = 1, release: int | None = 17) -> str:
    """A song whose channels all play another instrument at once, after so many notes."""
    events = {number: [Event(start, 24, FULL_GATE, start // (24 * notes) % 2, 60) for start in range(0, 2 * BAR, 24)]
              for number in range(channels)}
    score = Score(BAR, BAR // 4, 2, tempo, events)
    return write_song_file(Tags(), "folder", score, find_loops(score), [replace(ONE, release=release), TWO],
                           ["one", "two"])


def test_some_channels_are_late_if_addmusick_cannot_start_all_notes_at_once() -> None:
    fast, slow = (re.findall("/ r=(.) ; a bit late, so that AddmusicK has time to start all notes\n", text)
                  for text in (busy_song(tempo=61, channels=8), busy_song(tempo=30, channels=8)))
    assert set(fast) == {"1", "2"} and not slow


def test_an_envelope_is_only_set_back_from_the_second_note_on_if_addmusick_cannot_keep_up() -> None:
    """The instrument's name has just set it for the first one."""
    fast, slow = busy_song(tempo=61, channels=6, notes=2), busy_song(tempo=30, channels=6, notes=2)
    assert "one c (!800,-1) c two c c" in fast and '"one = @30 v200 (!801,3)"' in fast
    assert "one c c two c c" in slow and '"one = @30 v200 (!800,-1) (!801,3)"' in slow


def test_all_channels_are_on_time_if_addmusick_needs_little_for_their_instruments() -> None:
    assert "a bit late" not in busy_song(tempo=61, channels=6, release=None)


def test_a_channel_that_holds_a_note_where_the_song_loops_is_not_late() -> None:
    held = {number: [Event(BAR, BAR + 96, FULL_GATE, 0, 60)] for number in range(2)}
    busy = {number: [Event(start, 12, FULL_GATE, start // 12 % 2, 60) for start in range(0, 2 * BAR, 12)]
            for number in range(2, 8)}
    score = Score(BAR, BAR // 4, 2, 61, held | busy)
    text = write_song_file(Tags(), "folder", score, find_loops(score), [replace(ONE, release=17), TWO], ["one", "two"])
    late = [line for line in text.splitlines() if "a bit late" in line]
    assert late and not any(line.startswith(("#0", "#1")) for line in late)
