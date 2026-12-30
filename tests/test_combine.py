from itertools import chain, pairwise

import pytest

from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.sample import Sample
from gen2smw.reading.drums import Hit
from gen2smw.score.combine import combine_voices

END = 100_000
INSTRUMENTS = [Instrument(Sample(b"", 32000, 255, 0), 0x0400, 0)] * 10


def combined(voices: dict[int, list[tuple[int, int, int]]],
             loop: range | None = range(END)) -> dict[int, list[tuple[int, int, int]]]:
    """What each channel plays. Each sound is its start, end and instrument."""
    played = {voice: [(Hit(start, end, 0), number) for start, end, number in sounds]
              for voice, sounds in voices.items()}
    channels = combine_voices(played, INSTRUMENTS, loop)
    return {voice: [(hit.start, hit.end, number) for hit, number in sounds] for voice, sounds in channels.items()}


def always(*voices: int) -> dict[int, list[tuple[int, int, int]]]:
    """Voices that never rest."""
    return {voice: [(0, END, voice)] for voice in voices}


def test_eight_voices_are_left_alone() -> None:
    voices = always(*range(7)) | {7: [(0, 100, 7)]}
    assert combined(voices) == voices


def test_a_voice_joins_the_one_with_the_same_instrument() -> None:
    voices = always(*range(6)) | {6: [(0, 100, 8)], 7: [(100, 200, 7)], 8: [(200, 300, 8)]}
    channels = combined(voices)
    assert len(channels) == 8
    assert [(0, 100, 8), (200, 300, 8)] in channels.values()
    assert [(100, 200, 7)] in channels.values()


def test_a_phrase_moves_as_a_whole() -> None:
    first, second = [(0, 100, 8), (200, 300, 8)], [(60_000, 60_100, 8), (60_200, 60_300, 8)]
    voices = always(*range(6)) | {6: [(50_000, END, 6)], 7: [(0, 55_000, 7)], 8: first + second}
    channels = combined(voices)
    assert channels[6] == first + voices[6]
    assert channels[7] == voices[7] + second


def test_single_notes_find_room_if_nothing_else_does() -> None:
    voices = always(*range(6)) | {6: [(0, 100, 6), (200, 300, 6)], 7: [(100, 200, 7), (300, 400, 7)],
                                  8: [(0, 100, 8), (100, 200, 8), (200, 300, 8), (300, 400, 8)]}
    channels = combined(voices)
    assert len(channels) == 8
    assert sorted(chain(*channels.values())) == sorted(chain(*voices.values()))
    assert all(before[1] <= after[0] for sounds in channels.values() for before, after in pairwise(sounds))


@pytest.mark.parametrize("loop", [range(50_000, END), None])
def test_what_plays_only_once_can_share_a_channel_with_what_rings_into_the_loop(loop: range | None) -> None:
    rings = [(60_000, END + 5_000, 7)]
    voices = always(*range(7)) | {7: rings, 8: [(0, 100, 8)]}
    assert [(0, 100, 8), *rings] in combined(voices, loop).values()
    with pytest.raises(ValueError, match="more than 8 voices"):
        combined(voices)


def test_nine_voices_at_once_are_refused() -> None:
    with pytest.raises(ValueError, match="more than 8 voices are heard at once at 1.00 s"):
        combined(always(*range(8)) | {8: [(44_100, 50_000, 8)]})
