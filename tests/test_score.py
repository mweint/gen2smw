import math
import random
from dataclasses import replace
from itertools import accumulate

import pytest

from gen2smw.instruments import listen
from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.sample import Sample
from gen2smw.reading.drums import Hit
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.song import Song, Sound
from gen2smw.reading.vgm import FRAME, PAL_FRAME, RATE
from gen2smw.reading.vibrato import Vibrato
from gen2smw.reading.ym2612 import Patch, Speakers
from gen2smw.score.arrange import arrange
from gen2smw.score.clock import find_clock
from gen2smw.score.lengths import Length, choose_lengths, key_off
from gen2smw.score.notation import (
    QUARTER,
    SIXTEENTH,
    Event,
    Score,
    SideChange,
    Slide,
    Swell,
    TempoChange,
    VibratoChange,
    next_free_tick,
    ticks_to_settle,
)
from gen2smw.score.placed_note import PlacedNote
from gen2smw.score.swells import cut_swells
from gen2smw.score.write import write_score

STEP = 5512  # a sixteenth note at 120 BPM, in log steps
BAR = 16 * STEP
PATCH = Patch(0, 0, 0, 0, ())
VIBRATO = Vibrato(hz=1.0, cents=20.0, wait=0.5)


def score(voices: dict[int, list[Sound]], vibrato: Vibrato | None = None) -> dict[int, list[Event]]:
    """What is written for four bars, with one instrument."""
    return whole_score(voices, 64, 0.0, vibrato).channels


def whole_score(voices: dict[int, list[Sound]], sixteenths: float, loop: float | None,
                vibrato: Vibrato | None = None) -> Score:
    """What is written for a song that takes this long. `loop` is where it loops back to, or None if it ends."""
    song = Song(sixteenths * STEP / RATE, voices, (), None if loop is None else loop * STEP / RATE)
    played = {voice: [(sound, 0) for sound in sounds] for voice, sounds in voices.items()}
    instrument = Instrument(Sample(b"", 32000, 255, 0), 0x0400, 0, vibrato=vibrato)
    return write_score(song, played, [instrument])


def hits(*starts: float) -> list[Hit]:
    """Drum hits. Starts are in sixteenths."""
    return [Hit(round(start * STEP), round(start * STEP) + STEP, 0) for start in starts]


def starts(events: list[Event]) -> list[float]:
    """In sixteenths."""
    return [event.start / SIXTEENTH for event in events]


def test_a_frame_early_or_late_is_still_on_the_beat() -> None:
    frame = FRAME / STEP
    late = [beat + (0, 0.9 * frame, -0.9 * frame, 0)[beat % 4] for beat in range(64)]
    assert starts(score({0: hits(*late)})[0]) == list(range(64))


def test_more_than_a_frame_off_the_beat_is_kept() -> None:
    [events] = score({0: hits(*range(20), 20.5, *range(22, 64))}).values()
    assert starts(events)[20] == 20.5


@pytest.mark.parametrize("together, goes_past", [(1, False), (6, True)])
def test_a_note_that_starts_late_can_go_past_the_bar_line(together: int, goes_past: bool) -> None:
    # With five others that start with it, it starts so late that it would end more than a frame too soon.
    notes = [PlacedNote(channel, start=168, instrument=0, pitch=60, bend=None, room=48, wanted=25.2, lasts=100,
                        tick=0.0103, frame=FRAME / RATE)
             for channel in range(together)]
    assert (choose_lengths(notes, 192)[0].ticks > 24) == goes_past


def test_a_note_with_a_release_rings_until_the_next_one() -> None:
    # AddmusicK would cut it off in a rest after it, because the q that lets go of it early counts for the rest too.
    note = PlacedNote(0, start=0, instrument=0, pitch=60, bend=None, room=40, wanted=8, lasts=200, tick=0.0116,
                      frame=FRAME / RATE, rings=40)
    assert choose_lengths([note], 192) == [Length(40, 0)]


def test_a_ring_goes_on_in_a_rest_past_the_bar_line() -> None:
    """It bends until shortly before it's let go, so its q can't be low enough to let it ring in its own length."""
    slides = (Slide(at=3, ticks=33, pitch=65, early=False), Slide(at=36, ticks=33, pitch=70, early=False))
    note = PlacedNote(0, start=30, instrument=0, pitch=60, bend=None, room=342, wanted=168, lasts=1000, tick=0.00828,
                      frame=FRAME / RATE, rings=338, slides=slides)
    [length] = choose_lengths([note], 144)
    assert length.ticks + length.rest == 342
    assert 36 + 96 + key_off(length.ticks - 36 - 96, length.gate) == pytest.approx(168, abs=2)
    assert length.ticks + key_off(length.rest, length.gate) >= 330


def test_the_gate_of_a_note_counts_from_its_last_tie_even_after_the_song_has_looped() -> None:
    change = VibratoChange(340, VIBRATO.hz, VIBRATO.cents)
    note = PlacedNote(0, start=96, instrument=0, pitch=60, bend=None, room=480, wanted=364, lasts=1000, tick=0.0083,
                      frame=FRAME / RATE, vibrato_changes=(change,), seam=96)
    [length] = choose_lengths([note], 192)
    assert change.at + key_off(length.ticks - change.at, length.gate) == pytest.approx(364, abs=2)


def test_a_note_does_not_end_on_the_bar_line_if_it_still_rings() -> None:
    """The next instrument can be set there, before a phrase that starts with a rest."""
    note = PlacedNote(0, start=0, instrument=0, pitch=60, bend=None, room=216, wanted=188, lasts=1000, tick=0.0105,
                      frame=FRAME / RATE, rings=216)
    [length] = choose_lengths([note], 192)
    assert length.ticks > 192 or length.ticks + length.rest == 216


def test_a_new_tempo_starts_new_bars_and_the_first_one_comes_back_with_the_loop() -> None:
    """Five and a half bars at 120 BPM, and then eight at 109."""
    rhythm = [16 * bar + place for bar in range(8) for place in (0, 3, 4, 6, 8, 11, 12, 14)]
    fast = [place for place in rhythm if place < 88]
    length = 88 + 1.1 * 128
    written = whole_score({0: hits(*fast, *(88 + 1.1 * place for place in rhythm))}, length, loop=0.0)
    assert written.tempo == 48
    assert written.tempo_changes == (TempoChange(0, 48), TempoChange(8 * written.bar, 44))
    assert starts(written.channels[0]) == [*fast, *(128 + place for place in rhythm)]
    assert written.seconds == pytest.approx(length * STEP / RATE, rel=0.005)


def test_an_intro_can_have_other_tempos_than_the_loop() -> None:
    """Four bars at 120 BPM, and then a loop of four bars at 133 and four at 109. The loop starts in its own tempo."""
    rhythm = [16 * bar + place for bar in range(4) for place in (0, 3, 4, 6, 8, 11, 12, 14)]
    loop, slower = 64, 64 + 0.9 * 64
    length = slower + 1.1 * 64
    sounds = hits(*rhythm, *(loop + 0.9 * place for place in rhythm), *(slower + 1.1 * place for place in rhythm))
    written = whole_score({0: sounds}, length, loop=loop)
    assert (written.loop, written.end) == (64 * SIXTEENTH, 192 * SIXTEENTH)
    assert (written.tempo, written.tempo_changes) == (
        48, (TempoChange(64 * SIXTEENTH, 54), TempoChange(128 * SIXTEENTH, 44)))
    assert starts(written.channels[0]) == [*rhythm, *(64 + place for place in rhythm),
                                           *(128 + place for place in rhythm)]


@pytest.mark.parametrize("loop", [None, 0.0])
def test_a_song_without_a_beat_still_has_every_note_within_a_frame(loop: float | None) -> None:
    """Every note comes a bit later after the one before than that did, by another part of a sixteenth."""
    sounds = hits(*(2 * place + 0.03 * place ** 1.7 for place in range(24)))
    song = Song(sounds[-1].end / RATE + 0.5, {0: sounds}, (), loop)
    played = {0: [(sound, 0) for sound in sounds]}
    clock = find_clock(song, played)
    written = write_score(song, played, [Instrument(Sample(b"", 32000, 255, 0), 0x0400, 0)])
    seconds = [clock.seconds(0, written.ticks_between(0, event.start) + 1)[-1] for event in written.channels[0]]
    assert seconds == pytest.approx([sound.start / RATE for sound in sounds], abs=FRAME / RATE)


@pytest.mark.parametrize("loop", [None, 0.0])
def test_drums_stay_within_a_frame_without_a_beat(loop: float | None) -> None:
    """The hits come at random, so nothing shows how late each drum usually is."""
    dice = random.Random(1)
    times = [*accumulate((dice.randrange(4, 20) * FRAME for _ in range(89)), initial=0)]
    sounds = [Hit(time, time + FRAME, number % 3) for number, time in enumerate(times)]
    song = Song(sounds[-1].end / RATE + 0.1, {0: sounds}, (), loop)
    played = {0: [(sound, 0) for sound in sounds]}
    clock = find_clock(song, played)
    written = write_score(song, played, [Instrument(Sample(b"", 32000, 255, 0), 0x0400, 0)])
    assert (written.bar, written.beat, written.skips, written.tempo_changes) == (4 * QUARTER, QUARTER, (), ())
    seconds = [clock.seconds(0, written.ticks_between(0, event.start) + 1)[-1] for event in written.channels[0]]
    assert seconds == pytest.approx([time / RATE for time in times], abs=FRAME / RATE)


def test_two_notes_in_a_channel_are_never_on_the_same_tick() -> None:
    """The song loops to its start, but the last note is so late that its closest beat is the first one's."""
    [events] = score({0: hits(*range(63), 63.95)}).values()
    assert starts(events)[0] == 0
    assert 63 < starts(events)[-1] < 64


def test_a_loop_that_is_no_whole_number_of_bars_has_a_short_last_one() -> None:
    rhythm = [16 * bar + place for bar in range(6) for place in (0, 3, 4, 6, 8, 11, 12, 14)]
    written = whole_score({0: hits(*(place for place in rhythm if place < 91))}, 91, loop=0.0)
    assert (written.bar, written.bars) == (16 * SIXTEENTH, 6)
    assert written.skips == (range(91 * SIXTEENTH, 96 * SIXTEENTH),)
    assert written.end == 91 * SIXTEENTH


def test_a_european_song_is_the_same_but_slower() -> None:
    """Its game only updates the music 50 times a second, so its notes can be 20 ms off."""
    slower = PAL_FRAME / FRAME
    late = [round(place * STEP / FRAME) for place in range(64)]
    american, european = ([Hit(frames * frame, (frames + 4) * frame, 0) for frames in late]
                          for frame in (FRAME, PAL_FRAME))
    first, second = (write_score(Song(64 * STEP * times / RATE, {0: sounds}, (), 0.0, frame),
                                 {0: [(sound, 0) for sound in sounds]}, [Instrument(Sample(b"", 32000, 255, 0), 0x0400, 0)])
                     for sounds, times, frame in ((american, 1, FRAME), (european, slower, PAL_FRAME)))
    assert first.channels == second.channels
    assert (first.tempo, second.tempo) == (48, 40)


def test_a_steady_song_can_open_with_a_free_run() -> None:
    run = [0, *(3 + 1.37 * place for place in range(12))]
    assert whole_score({0: hits(*run, *range(20, 192))}, 192, loop=0.0).tempo_changes == ()


def test_a_triplet_is_seen_across_voices() -> None:
    """An uneven time only counts as part of a triplet if the next part is there too."""
    second, third = 8 + 2 / 3, 8 + 4 / 3
    voices = score({0: hits(*range(9), second, *range(10, 64)), 1: hits(0, third)})
    assert starts(voices[0])[9] == pytest.approx(second)
    assert starts(voices[1])[1] == pytest.approx(third)


def note(start: int, *pitches: tuple[float, float]) -> Note:
    """Half a bar long. Each pitch is when it starts, in sixteenths, and Hz."""
    begin = start * STEP
    bends = tuple((begin + round(at * STEP), hz) for at, hz in pitches)
    return Note(0, begin, begin + 8 * STEP, bends, 4, PATCH, 0, 0)


def bent_after(sixteenths: float, vibrato: Vibrato | None = None) -> list[Slide]:
    """The slides of a note that goes up by half a semitone after a while."""
    plain = [note(start, (0, 440.0)) for start in range(0, 56, 8)]
    bent = note(56, (0, 440.0), (sixteenths, 440 * 2 ** (0.5 / 12)))
    return list(score({0: [*plain, bent]}, vibrato)[0][-1].slides)


def test_a_bend_becomes_slides_at_the_right_time() -> None:
    assert bent_after(4) == [Slide(4 * SIXTEENTH, 0, 69.5)]


def test_a_short_note_that_bends_like_a_long_one_is_let_go_in_time() -> None:
    """The long one goes on to bend after the short one is over, and most others are shorter than their place."""
    bend = (0, 440.0), (2, 440 * 2 ** (1 / 12))
    long, short = note(0, *bend, (6, 440 * 2 ** (2 / 12))), note(16, *bend)
    others = [replace(note(start, (0, 440.0)), end=round((start + 1.3) * STEP)) for start in range(32, 64, 2)]
    events = score({0: [long, replace(short, end=20 * STEP), note(20, (0, 440.0)), *others]})[0]
    assert key_off(events[1].length, events[1].gate) == pytest.approx(4 * SIXTEENTH, abs=2)


def test_a_slide_right_after_another_has_to_settle_for_longer() -> None:
    last = Slide(48, 1, 64.0)
    assert ticks_to_settle((Slide(24, 12, 65.0), last)) == 2
    assert ticks_to_settle((Slide(24, 24, 65.0), last)) == 3
    assert ticks_to_settle((Slide(12, 12, 66.0), Slide(24, 24, 65.0), last)) == 4
    assert ticks_to_settle((Slide(12, 12, 66.0), Slide(24, 21, 65.0), last)) == 2
    assert ticks_to_settle((Slide(24, 24, 65.0), last), ties=(36,)) == 4


def test_all_notes_of_an_instrument_that_bends_down_are_marked() -> None:
    down = note(8, (0, 440.0), (4, 440 * 2 ** (-0.5 / 12)))
    events = score({0: [note(0, (0, 440.0)), down, *(note(start, (0, 440.0)) for start in range(16, 64, 8))]})[0]
    assert all(event.lowered for event in events)


def test_a_bend_before_the_vibrato_starts_is_marked() -> None:
    """At 1 Hz, that is after half a second, or four sixteenths."""
    assert [slide.early for slide in bent_after(2, VIBRATO)] == [True]
    assert [slide.early for slide in bent_after(6, VIBRATO)] == [False]


def test_a_vibrato_starts_and_stops_with_the_games() -> None:
    begin = 56 * STEP
    held = replace(note(56, (0, 440.0)), later_vibratos=((begin + 2 * STEP, VIBRATO), (begin + 4 * STEP, None)))
    event = score({0: [*(note(start, (0, 440.0)) for start in range(0, 56, 8)), held]})[0][-1]
    assert event.vibrato == VibratoChange(2 * SIXTEENTH, VIBRATO.hz, VIBRATO.cents)
    assert event.vibrato_changes == (VibratoChange(4 * SIXTEENTH, 0, 0),)


def changing(**changes: tuple) -> Event:
    """How a note of eight sixteenths is written whose volume or speakers change."""
    plain = [note(start, (0, 440.0)) for start in range(0, 56, 8)]
    return score({0: [*plain, replace(note(56, (0, 440.0)), **changes)]})[0][-1]


def test_a_note_that_gets_softer_at_once_has_a_new_volume() -> None:
    event = changing(volumes=((0, 0), (4 * STEP, 8)))  # 6 dB, which is a v that is about 0.7 times as high
    [swell] = event.swells
    assert (swell.at, swell.ticks) == (4 * SIXTEENTH, 0)
    assert swell.volume / event.volume == pytest.approx(0.71, abs=0.06)


def test_a_note_that_fades_step_by_step_slides() -> None:
    event = changing(volumes=tuple((frame * FRAME, frame // 3) for frame in range(0, 60, 3)))  # 15 dB in a second
    assert len(event.swells) <= 2 and all(swell.ticks for swell in event.swells)
    assert event.swells[-1].volume / event.volume == pytest.approx(0.44, abs=0.06)


def test_a_note_that_goes_to_one_speaker_is_as_loud_there() -> None:
    """AddmusicK makes a sound louder when it moves it there."""
    event = changing(speakers=Speakers.BOTH, sides=((0, Speakers.BOTH), (4 * STEP, Speakers.LEFT)))
    assert event.sides == (SideChange(4 * SIXTEENTH, Speakers.LEFT),)
    [swell] = event.swells
    assert (swell.at, swell.ticks) == (4 * SIXTEENTH, 0)
    assert swell.volume / event.volume == pytest.approx(0.8, abs=0.06)


def test_notes_that_fade_alike_are_written_alike() -> None:
    """One of them does it a frame later."""
    fades = [tuple((max(step, 0), quieter) for step, quieter in ((0, 0), (2 * STEP + late, 8), (4 * STEP + late, 16)))
             for late in (0, FRAME)]
    notes = [replace(note(start, (0, 440.0)), volumes=fades[start // 8 % 2]) for start in range(0, 64, 8)]
    events = score({0: notes})[0]
    assert len({(event.volume, event.swells) for event in events}) == 1


def test_a_note_that_is_too_loud_has_its_own_volume() -> None:
    notes = [note(start, (0, 440.0 + start)) for start in range(0, 64, 8)]
    song, instrument = Song(64 * STEP / RATE, {0: notes}, ()), Instrument(Sample(b"", 32000, 200, 0), 0x0400, 0)
    louder = {(0, listen.alone(notes[3], exactly=True)): 6.0}
    events = write_score(song, {0: [(note, 0) for note in notes]}, [instrument], louder).channels[0]
    assert [event.volume for event in events if event != events[3]] == [None] * 7
    assert 40 * math.log10(events[3].volume / 200) == pytest.approx(-6, abs=1.5)  # AddmusicK squares it


def test_a_swell_that_is_cut_short_stops_on_its_way() -> None:
    swells = Swell(0, 24, 100), Swell(48, 48, 200), Swell(96, 0, 50)
    assert [*cut_swells(swells, 200, 72)] == [Swell(0, 24, 100), Swell(48, 24, 150)]


def test_a_vibrato_that_changes_during_quick_slides_waits_for_the_next_one() -> None:
    """AddmusicK reads a slide on the second tick of its tie, so there's no room for anything else before that."""
    slides = Slide(24, 1, 62.0), Slide(26, 1, 64.0), Slide(28, 12, 66.0)
    assert [next_free_tick(at, slides) for at in (20, 24, 25, 27, 29, 40)] == [20, 24, 26, 28, 30, 40]


def test_a_bend_that_only_takes_ee_leaves_room_for_everything() -> None:
    assert next_free_tick(25, (Slide(24, 0, 60.2), Slide(26, 0, 60.4))) == 25


def test_the_bar_is_the_one_that_repeats() -> None:
    song_length = 48 * STEP / RATE  # three bars of 4/4 or two of 6/4
    for beats, bar in ((0, 6, 10), 16), ((0, 10, 14, 18), 24):
        played = {0: [(hit, 0) for hit in hits(*(start + beat for start in range(0, 48, bar) for beat in beats))]}
        song = Song(song_length, {}, ())
        assert write_score(song, played, [Instrument(Sample(b"", 32000, 255, 0), 0x0400, 0)]).bar == bar * SIXTEENTH


def test_a_part_that_moves_to_another_voice_stays_in_one_channel() -> None:
    def tune(first: int, voice: int) -> list[Note]:
        return [Note(voice, start * STEP, start * STEP + STEP, ((start * STEP, 220.0 + 20 * start),), 4, PATCH, 0, 0)
                for start in range(first, first + 8)]

    bass, melody = 0, 1
    played = {0: [*((note, bass) for note in tune(0, 0)), *((note, melody) for note in tune(8, 0))],
              1: [*((note, melody) for note in tune(0, 1)), *((note, bass) for note in tune(8, 1))]}
    instruments = [Instrument(Sample(data, 32000, 255, 0), 0x0400, 0) for data in (b"bass", b"melody")]
    channels = arrange(played, instruments, Song(16 * STEP / RATE, {}, (), 0.0))
    assert [{number for _, number in sounds} for sounds in channels.values()] == [{bass}, {melody}]
    assert [len(sounds) for sounds in channels.values()] == [16, 16]


def test_the_loop_starts_on_the_first_bar_line_after_the_intro() -> None:
    """What the loop plays before that bar line comes again at its end."""
    written = whole_score({0: hits(*range(84))}, 83.5, loop=19.5)
    assert (written.loop, written.end) == (32 * SIXTEENTH, 96 * SIXTEENTH)
    assert starts(written.channels[0]) == list(range(96))


def test_a_note_at_the_end_of_the_loop_is_held_into_its_start() -> None:
    bass = [Note(0, start * STEP, (start + ticks) * STEP, ((start * STEP, 440.0),), 4, PATCH, 0, 0)
            for start, ticks in ((0, 4), (8, 12), (32, 4), (48, 4), (64, 4), (72, 12))]
    written = whole_score({0: bass, 1: hits(*range(80))}, 79.5, loop=15.5)
    assert (written.loop, written.end) == (16 * SIXTEENTH, 80 * SIXTEENTH)
    ends = [event.start + event.length for event in written.channels[0]]
    assert (ends[1], ends[-1]) == (20 * SIXTEENTH, 84 * SIXTEENTH)


def test_a_song_that_ends_has_no_loop() -> None:
    written = whole_score({0: hits(*range(60))}, 60, loop=None)
    assert written.loop is None
    assert starts(written.channels[0]) == list(range(60))
