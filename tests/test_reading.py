from dataclasses import replace

import numpy as np

from gen2smw.reading import drums, fm, mending, song as reading, vgm, ym2612 as ym
from gen2smw.reading.song import read_song


def test_log_round_trip(log):
    assert vgm.read(vgm.write(log)).commands == log.commands


def test_independent_carrier_and_patch_changes(log):
    writes = (vgm.Command(1500, 0, ym.ATTENUATION + 12, 10),
              vgm.Command(3000, 0, ym.PANNING, ym.Speakers.RIGHT),
              vgm.Command(4500, 0, ym.ATTENUATION, 20))
    changed = replace(log, commands=tuple(sorted(log.commands + writes, key=lambda c: c.time)))
    first, second, *rest = fm.read(changed)
    assert first.volumes == ((0, 0), (1500, 10))
    assert first.sides == ((0, ym.Speakers.LEFT), (3000, ym.Speakers.RIGHT))
    assert first.end == second.start == 4500
    assert second.patch != first.patch


def test_intro_and_one_period(log, renders):
    intro = replace(log, loop=vgm.RATE // 2)
    changed = tuple(c._replace(value=20) if c.time == 0 and c.register == ym.ATTENUATION else c
                    for c in intro.commands)
    song = read_song(replace(intro, commands=changed))
    assert song.loop == range(intro.loop, intro.length)
    assert len(song.parts) == 4


def test_note_that_starts_just_before_the_loop_point_is_in_the_loop(log, renders):
    # The log comes back 2 ms after this note's key-on, so its repeat is cut off at the end.
    changed = tuple(c._replace(value=20) if c.time == 0 and c.register == ym.ATTENUATION else c for c in log.commands)
    song = read_song(replace(log, commands=changed, loop=vgm.RATE // 2 + 100))
    assert song.loop == range(vgm.RATE // 2, log.length - 100)
    assert [p.start >= song.loop.start for p in song.parts] == [False, True, True, True]


def test_a_hit_superseded_next_frame(log, renders):
    start = vgm.FRAME
    commands = (vgm.Command(0, 0, ym.DAC_ON, 0x80),)
    runs = tuple(vgm.Run(0, list(range(t, t + 500, 5)), bytearray([0, 255] * 50)) for t in (0, start))
    song = read_song(vgm.Log(commands, vgm.RATE, runs=runs))
    assert [p.start for p in song.parts] == [start]

def test_square_and_noise_follow_the_same_clock():
    from gen2smw.reading import square, sn76489 as sn
    from gen2smw.reading.vgm import Command, Log, SQUARE, RATE

    commands = [Command(0, SQUARE, r, v) for r, v in ((4, 200), (5, 2), (6, 7), (7, 0))]
    commands.append(Command(RATE // 4, SQUARE, 4, 198))
    tone, noise = square.read(Log(tuple(commands), RATE))
    assert (tone.patch, noise.patch) == (sn.Waveform.SQUARE, sn.Waveform.NOISE)
    assert len(tone.pitches) == len(noise.pitches) == 2
    assert tone.pitches[-1][1] == sn.NOISE_BITS * noise.pitches[-1][1]


def test_second_strike_is_another_drum():
    rng = np.random.default_rng(1)
    drum = 128 + 100 * np.exp(-np.arange(1200) / 200) * rng.uniform(-1, 1, 1200)

    def joined(second):
        first = vgm.Run(0, list(range(0, 4000, 5)), bytearray(drum[:800].astype(np.uint8)))
        after = vgm.Run(5000, list(range(4000, 4000 + 5 * len(second), 5)), bytearray(second.astype(np.uint8)))
        return len(mending.mended([first, after])) == 1
    assert joined(drum[800:])  # the rest of it
    assert not joined(np.r_[drum[800:1000], drum[:800]])  # a pause and a new hit


def test_usual_drum_stops_as_long_as_most():
    fade = np.exp(-np.arange(1200) / 300)
    samples = bytes((128 + 90 * np.random.default_rng(9).uniform(-1, 1, 1200) * fade).astype(np.uint8))
    places = np.random.default_rng(7).integers(1, 149, 5)
    hits = [np.cumsum(np.where(np.arange(1200) % 150 == place, stop, 4))
            for place, stop in zip(places, (60, 90, 100, 110, 140))]
    assert drums._most_usual(hits, hits, samples) is hits[2]


def test_a_chord_held_into_the_repeat_keeps_the_opening_apart():
    def note(voice, start, end):
        return fm.Note(voice, start, end, None, 4, ((start, 440.0),), ((start, 0),), ((start, 3),), 0)
    log = vgm.Log((), 10 * vgm.RATE, 2 * vgm.RATE)  # its first two seconds come again at 8 s
    opening = [note(0, 0, vgm.RATE), note(0, 8 * vgm.RATE, 9 * vgm.RATE)]
    assert reading._period(log, opening) == range(0, 8 * vgm.RATE)
    chord = note(1, 7 * vgm.RATE, 9 * vgm.RATE)
    assert reading._period(log, sorted([*opening, chord], key=lambda n: n.start)) == range(2 * vgm.RATE, 10 * vgm.RATE)
