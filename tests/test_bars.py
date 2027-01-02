"""The same bar is played one way, as far as each time it's played allows."""

from dataclasses import replace

import numpy as np

from gen2smw import bars, beat, channels, lengths, text
from gen2smw.emulator import SNES_RATE
from gen2smw.reading.vgm import RATE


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


def test_a_rest_leaves_a_note_ringing(song, bank):
    a, b, *_ = song.parts
    time = np.arange(2 * SNES_RATE) / SNES_RATE
    ringing = replace(a, source=replace(a.source, end=a.source.start + RATE // 20),
                      audio=np.sin(2 * np.pi * 220 * time) * 10 ** (-time * 1.5))  # 36 dB down after 1.2 seconds
    timing = beat.Beat(.01, {}, 192, None)
    line = [channels.Play(ringing, 150, 0), channels.Play(b, 500, 0)]
    rings = replace(bank, instruments=[replace(item, release=9) for item in bank.instruments], lasts={ringing: .3, b: b.held})
    first, last = lengths.lengths([line], timing, rings)[0]
    assert abs(first.sounds * timing.tick - .05) <= lengths.OFF
    # The driver stops what still rings when the rest's own gate ends, so the bar can't end before that.
    assert first.ticks + lengths.sounding(first.rests, first.gate) >= 120 - lengths.OFF / timing.tick - 1
    (_, stop, _), *_ = (bar for bar in text._bars([first, last], timing, 700) if first in bar[2])
    assert stop == first.end + first.rests > 192
    looped = replace(timing, loop=range(600, 1200))  # what it comes back to is far away
    first, last = lengths.lengths([line], looped, rings)[0]
    assert 192 < first.end + first.rests <= last.start


def test_a_note_that_ran_out_is_not_let_go_of_while_its_sample_still_sounds(song, bank):
    a, b, *_ = song.parts
    timing = beat.Beat(.01, {}, 192, None)
    line = [channels.Play(a, 0, 0), channels.Play(b, 48, 0)]
    item = bank.instruments[0]
    fades = replace(item, release=9, sample=replace(item.sample, sustain=24))  # 24 falls 36 dB in 0.33 seconds
    first, _ = lengths.lengths([line], timing, replace(bank, instruments=[fades], lasts={a: .15, b: b.held}))[0]
    assert fades.sample.envelope(first.sounds * timing.tick) < 10 ** (-lengths.SILENT / 20) * 1.1


def test_a_note_that_the_game_silences_gets_no_release(song, bank):
    a, b, *_ = song.parts
    time = np.arange(SNES_RATE) / SNES_RATE
    sound = np.sin(2 * np.pi * 220 * time)
    part = replace(a, source=replace(a.source, end=a.source.start + RATE // 10), audio=np.where(time < .1, sound, 0))
    timing = beat.Beat(.01, {}, 192, None)
    fades = replace(bank, instruments=[replace(item, release=9) for item in bank.instruments])

    def first(audio, after):
        silenced = replace(part, audio=audio)
        line = [channels.Play(silenced, 0, 0), channels.Play(b, after, 0)]
        return lengths.lengths([line], timing, replace(fades, lasts={silenced: .1, b: b.held}))[0][0]
    assert first(part.audio, 96).stops
    assert not first(sound * 10 ** (-time), 96).stops  # it rings
    assert not first(part.audio[:SNES_RATE // 10], 96).stops  # the log ends
    assert not first(part.audio, 8).stops  # the next note is right after it
