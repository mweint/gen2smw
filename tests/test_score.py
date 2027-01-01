from dataclasses import replace

import numpy as np
import pytest

from gen2smw import beat, channels, lengths, volume, pitch
from gen2smw.instruments import brr


def test_steady_beat(song):
    timing = beat.place(song)
    starts = list(timing.starts.values())
    assert starts[0] == 0
    assert len(set(np.diff(starts))) == 1
    assert starts[1] * timing.tick == pytest.approx(0.5)
    assert timing.loop is None


def test_count_loop_ticks(song):
    timing = beat.place(replace(song, loop=range(44100, 88200)))
    assert timing.loop.start == len(timing.loop)
    assert timing.loop.stop * timing.tick == pytest.approx(2)


def test_record_once_despite_volume(song, bank, renders):
    assert len(renders) == 2  # one source voice and one instrument take
    item, = bank.instruments
    assert item.sample.loop % brr.BLOCK == 0
    assert int.from_bytes(item.sample.data[:2], 'little') == item.sample.loop // brr.BLOCK * brr.BLOCK_BYTES
    assert item.sample.data[-brr.BLOCK_BYTES] & 3 == 3


def test_natural_decay_has_no_loop_or_silent_release(song, monkeypatch):
    from gen2smw import emulator
    from gen2smw.instruments.record import record

    def strike(log):
        time = np.arange(round(log.length * emulator.SNES_RATE / 44100)) / emulator.SNES_RATE
        tone = np.sin(2 * np.pi * 220 * time) * np.exp(-20 * time)
        return np.column_stack([tone, tone])

    monkeypatch.setattr(emulator, 'render', strike)
    instrument, = record(song).instruments
    assert instrument.sample.loop is None
    assert instrument.ring == 0
    assert instrument.sample.data[-brr.BLOCK_BYTES] & 3 == 1


def test_simultaneous_voices(song, bank):
    a = song.parts[0]
    b = replace(a, source=replace(a.source, voice=1))
    timing = replace(beat.place(song), starts={a: 0, b: 0})
    lines = channels.assign(timing, replace(bank, numbers={a: 0, b: 0}))
    assert [line[0].part for line in lines] == [a, b]


def test_ring_over_bar_and_cut_at_attack(song, bank):
    timing = beat.Beat(0.01, {}, 192, None)
    a, b = song.parts[:2]
    bank = replace(bank, instruments=[replace(bank.instruments[0], ring=0.1)])
    line = [channels.Play(a, 180, 0), channels.Play(b, 210, 0)]
    first, last = lengths.lengths([line], timing, bank)[0]
    assert first.end == 210
    assert last.ticks == 36


def test_same_level_and_quiet_notes(song, bank):
    timing = beat.place(song)
    lines = lengths.lengths(channels.assign(timing, bank), timing, bank)
    levels = volume.volumes(lines, bank, timing)
    a, b, c, d = [levels[n][0].volume for n in lines[0]]
    assert a == c > b == d


def test_swell_and_step():
    rise = volume._commands(25, np.linspace(2, 7, 40) ** 2, 1)
    assert len(rise) == 2 and rise[1].ticks == 39
    drop = volume._commands(20, np.repeat([40, 10], 10), 1)
    assert drop[-1].volume < drop[0].volume
    assert drop[-1].at == 10


def test_quiet_fade_uses_both_register_levels():
    loud, soft = [volume._commands(level, np.array([level]), 1)[0].volume for level in (3, 2)]
    assert list(volume.REGISTERS[soft:loud + 1]).count(3) > 1
    assert list(volume.REGISTERS[soft:loud + 1]).count(2) > 1


def test_bend_and_vibrato(song, bank):
    a = song.parts[0]
    source = replace(a.source, pitches=((0, 220), (4410, 440)), lfo=8, patch=replace(a.source.patch, vibrato=4))
    note = lengths.Written(replace(a, source=source), 0, 0, 25)
    data = pitch.pitches([[note]], bank, beat.Beat(0.01, {}, 192, None))[note]
    first, slide = data.bends
    assert slide.at == 10 and slide.key == first.key + 12
    assert data.vibrato and all(0 < n < 256 for n in data.vibrato)
