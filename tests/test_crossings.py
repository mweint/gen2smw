from gen2smw.instruments.instrument import PlayedSounds
from gen2smw.reading.fm_notes import Note, midi
from gen2smw.reading.ym2612 import Patch
from gen2smw.score.crossings import undo_crossings

PATCH = Patch(0, 0, 0, 0, ())
HIGH, LOW = [69, 67, 65, 64, 62, 60, 57, 57], [57, 55, 53, 52, 50, 48, 45, 45]


def notes(*pitches: int, instruments: str = "0" * 8) -> PlayedSounds:
    return [(Note(0, start, start + 10000, ((start, 440 * 2 ** ((pitch - 69) / 12)),), 4, PATCH, 0, 0), int(number))
            for start, pitch, number in zip(range(0, 80000, 10000), pitches, instruments)]


def pitches_of(sounds: PlayedSounds) -> list[int]:
    return [round(midi(sound.hz)) for sound, _ in sounds]


def test_a_run_in_octaves_has_one_octave_in_each_channel() -> None:
    """In Buttville: The Descent, the game gives each note of the run to any of two voices."""
    zigzag = notes(69, 55, 65, 64, 50, 48, 45, 57), notes(57, 67, 53, 52, 62, 60, 57, 45)
    channels = undo_crossings(dict(enumerate(zigzag)), None)
    assert [pitches_of(sounds) for sounds in channels.values()] == [HIGH, LOW]


def test_what_comes_after_the_run_stays_in_its_channel() -> None:
    zigzag = notes(69, 55, 65, 64, 50, 48, 45, 57, instruments="00000001"), notes(57, 67, 53, 52, 62, 60, 57, 45)
    channels = undo_crossings(dict(enumerate(zigzag)), None)
    assert [sounds[-1] for sounds in channels.values()] == [sounds[-1] for sounds in zigzag]


def test_parts_that_cross_only_once_are_not_changed() -> None:
    """In ToeJam Jammin', the two voices of a melody cross now and then."""
    once = {0: notes(*HIGH[:4], *LOW[4:]), 1: notes(*LOW[:4], *HIGH[4:])}
    assert undo_crossings(once, None) == once


def test_parts_can_end_traded_if_both_start_the_loop_together() -> None:
    """The loop can go back to just before its first notes."""
    zigzag = notes(69, 55, 65, 64, 50, 48, 45, 45), notes(57, 67, 53, 52, 62, 60, 57, 57)
    channels = undo_crossings(dict(enumerate(zigzag)), range(19000, 79000))
    assert [pitches_of(sounds) for sounds in channels.values()] == [HIGH, LOW]
