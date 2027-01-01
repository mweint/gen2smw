from dataclasses import replace

from gen2smw.reading import fm, vgm, ym2612 as ym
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


def test_a_hit_superseded_next_frame(log, renders):
    start = vgm.FRAME
    commands = (vgm.Command(0, 0, ym.DAC_ON, 0x80),)
    runs = tuple(vgm.Run(0, list(range(t, t + 500, 5)), bytearray([0, 255] * 50)) for t in (0, start))
    song = read_song(vgm.Log(commands, vgm.RATE, runs=runs))
    assert [p.start for p in song.parts] == [start]
