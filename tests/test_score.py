import pytest

from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.sample import Sample
from gen2smw.reading.drums import Hit
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.song import Song, Sound
from gen2smw.reading.vgm import FRAME, RATE
from gen2smw.reading.ym2612 import Patch
from gen2smw.score.arrange import arrange
from gen2smw.score.notation import SIXTEENTH, Event, Slide
from gen2smw.score.write import write_score

STEP = 5512  # a sixteenth note at 120 BPM, in log steps
BAR = 16 * STEP
PATCH = Patch(0, 0, 0, 0, ())


def score(voices: dict[int, list[Sound]], vibrato: tuple[float, float] | None = None) -> dict[int, list[Event]]:
    """What is written for four bars, with one instrument."""
    song = Song(4 * BAR / RATE, voices, (), 0.0)
    played = {voice: [(sound, 0) for sound in sounds] for voice, sounds in voices.items()}
    instrument = Instrument(Sample(b"", 32000, 255, 0), 0x0400, 0, vibrato=vibrato)
    return write_score(song, played, [instrument]).channels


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


def bent_after(sixteenths: float, vibrato: tuple[float, float] | None = None) -> list[Slide]:
    """The slides of a note that goes up by half a semitone after a while."""
    plain = [note(start, (0, 440.0)) for start in range(0, 56, 8)]
    bent = note(56, (0, 440.0), (sixteenths, 440 * 2 ** (0.5 / 12)))
    return list(score({0: [*plain, bent]}, vibrato)[0][-1].slides)


def test_a_bend_becomes_slides_at_the_right_time() -> None:
    assert bent_after(4) == [Slide(4 * SIXTEENTH, 0, 69.5)]


def test_all_notes_of_an_instrument_that_bends_down_are_marked() -> None:
    down = note(8, (0, 440.0), (4, 440 * 2 ** (-0.5 / 12)))
    events = score({0: [note(0, (0, 440.0)), down, *(note(start, (0, 440.0)) for start in range(16, 64, 8))]})[0]
    assert all(event.lowered for event in events)


def test_a_bend_before_the_vibrato_starts_is_marked() -> None:
    """At 1 Hz, that is after half a second, or four sixteenths."""
    assert [slide.early for slide in bent_after(2, vibrato=(1.0, 20.0))] == [True]
    assert [slide.early for slide in bent_after(6, vibrato=(1.0, 20.0))] == [False]


def test_the_bar_is_the_one_that_repeats() -> None:
    song_length = 48 * STEP / RATE  # three bars of 4/4 or two of 6/4
    for beats, bar in ((0, 6, 10), 16), ((0, 10, 14, 18), 24):
        played = {0: [(hit, 0) for hit in hits(*(start + beat for start in range(0, 48, bar) for beat in beats))]}
        song = Song(song_length, {}, (), 0.0)
        assert write_score(song, played, [Instrument(Sample(b"", 32000, 255, 0), 0x0400, 0)]).bar == bar * SIXTEENTH


def test_a_part_that_moves_to_another_voice_stays_in_one_channel() -> None:
    def tune(first: int, voice: int) -> list[Note]:
        return [Note(voice, start * STEP, start * STEP + STEP, ((start * STEP, 220.0 + 20 * start),), 4, PATCH, 0, 0)
                for start in range(first, first + 8)]

    bass, melody = 0, 1
    played = {0: [*((note, bass) for note in tune(0, 0)), *((note, melody) for note in tune(8, 0))],
              1: [*((note, melody) for note in tune(0, 1)), *((note, bass) for note in tune(8, 1))]}
    instruments = [Instrument(Sample(b"", 32000, 255, 0), 0x0400, 0)] * 2
    channels = arrange(played, instruments, 16 * STEP / RATE)
    assert [{number for _, number in sounds} for sounds in channels.values()] == [{bass}, {melody}]
    assert [len(sounds) for sounds in channels.values()] == [16, 16]
