import pytest

from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.sample import Sample
from gen2smw.reading.drums import Hit
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.song import Song
from gen2smw.reading.ym2612 import Patch
from gen2smw.score.arrange import arrange
from gen2smw.score.sort_notes import sort_notes

SONG = Song(1.0, {}, (), 0.0)
PATCH = Patch(0, 0, 0, 0, ())


@pytest.mark.parametrize(("powers", "order"), [
    ([1, 5, 3, 4, 6, 7], [0, 1, 2, 3, 4, 5]),
    ([4, 5, 1, 3, 6, 7, 8], [0, 1, 3, 4, 5, 6, 2]),
    ([4, 5, 1, 3, 2, 6, 7, 8], [0, 1, 3, 5, 6, 7, 4, 2]),
])
def test_sound_effects_cut_into_the_quietest_parts(powers: list[float], order: list[int]) -> None:
    instruments = [Instrument(Sample(b"", 32000, 255, 0, power), 0x0400, 0) for power in powers]
    played = {voice: [(Hit(0, 1000, voice), voice)] for voice in range(len(powers))}
    channels = arrange(played, instruments, SONG)
    assert [channels[channel][0][0].drum for channel in range(len(order))] == order


@pytest.mark.parametrize("count", [7, 8, 9, 10])
def test_the_quietest_parts_are_last_when_voices_share_a_channel(count: int) -> None:
    """Voices after the eighth go on with the parts of the first two."""
    instruments = [Instrument(Sample(b"", 32000, 255, 0, power), 0x0400, 0) for power in [2, 5, 1, 4, 6, 7, 8, 9]]
    played = {voice: [(Hit(2000 * (voice // 8), 1000 + 2000 * (voice // 8), 0), voice % 8)] for voice in range(count)}
    channels = arrange(played, instruments, SONG)
    parts = [{number for _, number in sounds} for sounds in channels.values()]
    assert len(parts) == min(count, 8)
    assert parts[6:] == ([{2}] if count == 7 else [{0}, {2}])
    assert sum(map(len, channels.values())) == count


def test_parts_that_change_places_all_at_once_stay_in_their_channels() -> None:
    """In each section every part is on another voice, so no trade between two channels helps by itself."""
    instruments = [Instrument(Sample(b"", 32000, 255, 0, power), 0x0400, 0) for power in (1, 2, 3, 4)]
    sections = (0, 1, 2, 3), (1, 2, 3, 0), (0, 1, 2, 3), (2, 3, 0, 1), (0, 1, 2, 3)
    played = {voice: [(Hit(30000 * start, 30000 * start + 1000, parts[voice]), parts[voice])
                      for start, parts in enumerate(sections)] for voice in range(4)}
    channels = arrange(played, instruments, Song(10.0, {}, (), None))
    assert [{number for _, number in sounds} for sounds in channels.values()] == [{0}, {1}, {2}, {3}]


def test_parts_that_change_places_on_a_beat_stay_in_their_channels_if_one_starts_a_bit_later() -> None:
    """In Buttville: The Descent, the voice that takes over the lead starts 7 ms after the one with the bass."""
    instruments = [Instrument(Sample(b"", 32000, 255, 0, power), 0x0400, 0) for power in (1, 2)]
    played = {voice: [(Hit(start, start + 10000, voice), part) for start, part in ((late, voice), (10000 + late, 1 - voice))]
              for voice, late in ((0, 300), (1, 0))}
    channels = arrange(played, instruments, Song(1.0, {}, (), None))
    assert all(len({number for _, number in sounds}) == 1 for sounds in channels.values())


def test_notes_that_are_on_any_free_voice_are_sorted_by_instrument() -> None:
    instruments = [Instrument(Sample(b"", 32000, 255, 0, power), 0x0400, 0) for power in (1, 2, 3)]
    played = {voice: [(Hit(10000 * beat, 10000 * beat + 5000, 0), (voice + beat * beat) % 3) for beat in range(9)]
              for voice in range(3)}
    channels = sort_notes(played, instruments, range(90000))
    assert sorted({number for _, number in sounds} for sounds in channels.values()) == [{0}, {1}, {2}]
    assert all(len(sounds) == 9 for sounds in channels.values())


@pytest.mark.parametrize(("release", "channels"), [(None, 2), (20, 1)])
def test_a_melody_stays_where_it_cuts_off_notes_with_a_release(release: int | None, channels: int) -> None:
    """Without one, the other notes are let go when the melody starts."""
    ringing = Instrument(Sample(b"", 32000, 255, 0, 1), 0x0400, 0, ring=1.0, release=release)
    melody = Instrument(Sample(b"", 32000, 255, 0, 2), 0x0400, 0)
    pitches = [(220.0, 0), (440.0, 1), (220.0, 0), (550.0, 1), (220.0, 0), (660.0, 1)] * 4
    sounds = [(Note(0, start, start + 5000, ((start, hz),), 4, PATCH, 0, 0, cut=start + 10000), number)
              for start, (hz, number) in zip(range(0, 240000, 10000), pitches)]
    assert len(arrange({0: sounds}, [ringing, melody], Song(6.0, {}, (), None))) == channels


def test_a_sorted_note_with_a_release_is_still_cut_off_when_it_was() -> None:
    """The first note only stops because another one starts, so that has to come right after it in its channel too."""
    ringing = Instrument(Sample(b"", 32000, 255, 0, 1), 0x0400, 0, ring=1.0, release=20)
    other = Instrument(Sample(b"", 32000, 255, 0, 2), 0x0400, 0)
    played = {0: [(Hit(0, 5000, 0), 0), (Hit(10000, 15000, 1), 1)],
              1: [(Hit(1000, 2000, 1), 1), (Hit(20000, 25000, 0), 0)]}
    channels = sort_notes(played, [ringing, other], None)
    assert [sound.start for sound, _ in channels[0]][:2] == [0, 10000]
