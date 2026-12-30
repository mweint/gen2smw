import numpy as np
import pytest

from gen2smw.instruments.instrument import Played
from gen2smw.reading.drums import Hit
from gen2smw.reading.vgm import FRAME, RATE
from gen2smw.score.bars import find_meter, find_pickup
from gen2smw.score.beat import place_sounds
from gen2smw.score.clock import LIKELY
from gen2smw.score.notation import SIXTEENTH
from gen2smw.score.placed_note import PlacedNote
from gen2smw.score.tempo import count_sixteenths
from gen2smw.score.tempo_changes import find_tempos


def played(starts: list[float], sixteenth: float, frame: int = FRAME) -> Played:
    """Drum hits, rounded to frames as games do. Starts are in sixteenths, which last so many frames."""
    times = [round(start * sixteenth) * frame for start in starts]
    return {0: [(Hit(time, time + frame, 0), 0) for time in times]}


def frames(starts: list[float], sixteenth: float) -> np.ndarray:
    """When the same hits start."""
    return np.array([hit.start / FRAME for hit, _ in played(starts, sixteenth)[0]])


@pytest.mark.parametrize("rhythm", [(0, 1, 2, 3, 4), (0, 1.5, 2, 3, 3.5), (0, 4), (0, 1, 2, 3, 4, 16 / 3, 20 / 3)])
def test_the_tempo_is_found_from_every_rhythm(rhythm: tuple[float, ...]) -> None:
    starts = [8 * half + place for half in range(16) for place in rhythm]
    assert count_sixteenths(frames(starts, 7.38), 128 * 7.38) == (128, True)


@pytest.mark.parametrize("change", [1.05, 0.9])
def test_a_new_tempo_starts_where_the_notes_get_slower_or_faster(change: float) -> None:
    rhythm = [16 * bar + place for bar in range(16) for place in (0, 3, 4, 6, 8, 11, 12, 14)]
    starts = frames([place if place < 128 else 128 + (place - 128) * change for place in rhythm], 7.38)
    tempos = find_tempos(starts, (128 + 128 * change) * 7.38)
    assert [tempo.eighths for tempo in tempos] == [64, 64]
    assert [tempo.sixteenth for tempo in tempos] == pytest.approx([7.38, 7.38 * change], rel=0.002)


def test_triplets_are_not_another_tempo() -> None:
    triplets = [4 * quarter + third for quarter in range(8) for third in (0, 4 / 3, 8 / 3)]
    starts = frames([*triplets, *range(32, 96)], 7.38)
    assert len(find_tempos(starts, None)) == 1


def test_a_song_that_slows_down_all_the_time_has_no_tempo() -> None:
    starts = np.cumsum([0, *range(9, 30)])
    assert not count_sixteenths(starts, starts[-1]).is_clear
    assert min(tempo.fit for tempo in find_tempos(starts, starts[-1])) < LIKELY


@pytest.mark.parametrize("rhythm, length", [((0, 2), 3.5), ((0, 2, 4, 16 / 3, 20 / 3), 8), ((0, 2 / 3, 4 / 3, 2), 4),
                                            ((0, 8 / 3, 16 / 3), 8), ((4 / 3, 4, 20 / 3), 8)])
def test_swing_and_triplets_are_put_where_they_are(rhythm: tuple[float, ...], length: float) -> None:
    starts = [length * time + place for time in range(32) for place in rhythm]
    placed = place_sounds(played(starts, 5.958), 5.958 / SIXTEENTH, FRAME, {})[0]
    assert placed == [round(start * SIXTEENTH) for start in starts]


def bars(sixteenths: int, rhythm: tuple[float, ...], pitches: tuple[float, ...] = (0.0,)) -> list[PlacedNote]:
    """Twelve bars of the same rhythm, on three instruments."""
    return [PlacedNote(channel=0, start=round((sixteenths * bar + place) * SIXTEENTH), instrument=i % 3,
                       pitch=pitches[i % len(pitches)],
                       bend=None, room=SIXTEENTH, wanted=SIXTEENTH, lasts=SIXTEENTH, tick=0.01, frame=FRAME / RATE)
            for bar in range(12) for i, place in enumerate(rhythm)]


@pytest.mark.parametrize("sixteenths, rhythm, beat", [
    (12, (0, 2, 4, 6, 7, 8, 10), 4),  # 3/4
    (14, (0, 2, 3.5, 5.5, 7, 9, 10.5, 12.5), 3.5),  # 7/8, swung
    (16, (0, 3, 4, 6, 8, 11, 12), 4),  # 4/4
    (20, (0, 2, 4, 7, 8, 12, 15, 16), 4),  # 5/4
    (24, (0, 2, 3, 5, 6, 9, 11, 12, 15, 18, 21, 22), 6),  # 12/8
])
def test_the_meter_is_found(sixteenths: int, rhythm: tuple[float, ...], beat: float) -> None:
    meter = find_meter(12 * sixteenths, bars(sixteenths, rhythm))
    assert meter == (sixteenths * SIXTEENTH, beat * SIXTEENTH)


def test_a_song_that_is_no_whole_number_of_bars_still_has_them() -> None:
    assert find_meter(191, bars(16, (0, 3, 4, 6, 8, 11, 12))).bar == 16 * SIXTEENTH
    assert find_meter(180, bars(16, (0, 3, 4, 6, 8, 11, 12))).bar == 16 * SIXTEENTH  # though it's ten bars of 9/8


@pytest.mark.parametrize("pitches, pickup", [((40.0, 70.0, 64.0), 0), ((70.0, 40.0, 64.0), 2)])
def test_the_bass_shows_whether_the_first_notes_come_before_the_bar_line(pitches: tuple[float, ...],
                                                                       pickup: int) -> None:
    assert find_pickup(bars(16, (0, 2, 10), pitches), 16 * SIXTEENTH) == pickup * SIXTEENTH
