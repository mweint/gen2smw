"""The grid is where the attacks fit best, not where the first one happens to be."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from gen2smw import beat

SIXTEENTH = 7.5  # frames


def _song(song, frames, loop=None):
    parts = [replace(song.parts[0], start=round(f * song.frame)) for f in frames]
    return SimpleNamespace(parts=parts, frame=song.frame, loop=loop and range(*(round(f * song.frame) for f in loop)))


def _placed(timing):
    return np.array([timing.starts[p] for p in sorted(timing.starts, key=lambda p: p.start)])


def test_a_late_first_attack_does_not_shift_the_others(song):
    places = np.array([0, 1, 2, 4, 5, 6, 8, 10, 11, 12, 14, 15] * 3) + np.repeat([0, 16, 32], 12)
    frames = np.floor(places * SIXTEENTH + 1)  # the game acts once per frame
    frames[0] += .7
    np.testing.assert_array_equal(_placed(beat.place(_song(song, frames))), places * beat.SIXTEENTH)


def test_an_attack_is_not_moved_to_a_subdivision_that_fits_anywhere(song):
    # A triplet of a sixteenth is closer together than a frame: one always fits, which says nothing.
    tick = 5.6 / beat.SIXTEENTH
    assert beat._attack(2.3 * tick, tick, 0, 99) == 2


def test_a_new_tempo_starts_on_the_grid(song):
    first = np.arange(64) * 7.5 + .4
    second = 64 * 7.5 + .9 + np.arange(64) * 5.6
    end = 64 * 7.5 + 64 * 5.6
    timing = beat.place(_song(song, [*first, *second], (0, end)))
    assert timing.changes and all(at % beat.SIXTEENTH == 0 for at, _ in timing.changes)
    assert timing.loop.start % beat.SIXTEENTH == timing.loop.stop % beat.SIXTEENTH
    assert np.mean(_placed(timing) % beat.SIXTEENTH == 0) > .95


def test_an_echo_stays_as_late_as_it_is(song):
    places = np.array([0, 2, 4, 6, 7, 9, 10, 12] * 6) + np.repeat(np.arange(6) * 16, 8)
    first = np.floor(places * SIXTEENTH + .5)
    echo = np.floor(places * SIXTEENTH + 1.9)  # one or two frames later, because the game acts once per frame
    band = _song(song, [*np.tile(first, 7), *echo])
    band.parts = [replace(part, source=replace(part.source, voice=i // len(first)))
                  for i, part in enumerate(band.parts)]
    band.parts.sort(key=lambda part: part.start)
    starts = beat.place(band).starts
    melody, late = (np.array([at for part, at in starts.items() if part.source.voice == i]) for i in (0, 7))
    np.testing.assert_array_equal(melody, places * beat.SIXTEENTH)
    np.testing.assert_array_equal(late - melody, 2)
