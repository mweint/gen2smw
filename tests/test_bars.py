"""The same bar is played one way, as far as each time it's played allows."""

from dataclasses import replace

from gen2smw import bars, beat, channels, lengths


def test_one_way_for_as_many_as_it_fits():
    chosen = bars.alike([1, 2, 3, 9], (0, 2, 9), lambda time, way: abs(time - way) <= 1, lambda way: way == 9)
    assert chosen == {1: 2, 2: 2, 3: 2, 9: 9}
    assert bars.alike([1], (0, 2), lambda *_: True, lambda way: way) == {1: 2}  # the plainest


def test_places_are_the_same_notes_in_a_bar(song, bank):
    a, b, c, d = song.parts
    timing = beat.Beat(.01, {}, 192, None)
    line = [channels.Play(part, start, 0) for part, start in ((a, 0), (b, 48), (c, 192), (d, 240))]
    assert sorted(map(len, bars.places([line], timing, bank))) == [2, 2]
    line[3] = replace(line[3], start=241)
    assert sorted(map(len, bars.places([line], timing, bank))) == [1, 1, 1, 1]


def test_a_bar_gets_one_length_but_not_a_note_let_go_early(song, bank):
    a, b, c, _ = song.parts
    timing = beat.Beat(.01, {}, 192, None)
    line = [channels.Play(part, start, 0) for part, start in ((a, 0), (b, 192), (c, 384))]
    held = replace(bank, instruments=[replace(item, release=0) for item in bank.instruments])
    one, two, three = lengths.lengths([line], timing, replace(held, lasts={a: .24, b: .25, c: .12}))[0]
    assert (one.ticks, one.gate) == (two.ticks, two.gate)
    assert abs(three.sounds * timing.tick - .12) <= lengths.OFF
