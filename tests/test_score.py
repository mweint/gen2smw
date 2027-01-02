from dataclasses import replace
from types import SimpleNamespace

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


def test_natural_decay_uses_chip_envelope(song, monkeypatch):
    from gen2smw import emulator
    from gen2smw.instruments.record import record

    def strike(log):
        time = np.arange(round(log.length * emulator.SNES_RATE / 44100)) / emulator.SNES_RATE
        tone = np.sin(2 * np.pi * 220 * time) * np.exp(-20 * time)
        return np.column_stack([tone, tone])

    monkeypatch.setattr(emulator, 'render', strike)
    parts = [replace(n, audio=n.audio * np.exp(-20 * np.arange(len(n.audio)) / emulator.SNES_RATE))
             for n in song.parts]
    bank = record(replace(song, parts=parts))
    instrument, = bank.instruments
    assert instrument.sample.loop is not None and instrument.sample.sustain > 0
    assert all(seconds <= part.held for part, seconds in bank.lasts.items())
    assert instrument.sample.data[-brr.BLOCK_BYTES] & 3 == 3


def test_self_ending_sound_keeps_its_attack(song, monkeypatch):
    from gen2smw import emulator
    from gen2smw.instruments import record, sample

    def strike(log):
        time = np.arange(round(log.length * emulator.SNES_RATE / 44100)) / emulator.SNES_RATE
        wave = np.sin(2 * np.pi * 220 * time) * (time < .18)
        return np.column_stack([wave, wave])

    monkeypatch.setattr(emulator, 'render', strike)
    instrument, = record.record(song).instruments
    sound = instrument.sample
    attack = abs(sound.wave[:round(.05 * sound.rate)]).max()
    assert 20 * np.log10(abs(sound.wave).max() / attack) <= sample.LEVEL


def test_one_shot_keeps_its_ring(song, monkeypatch):
    from gen2smw import emulator
    from gen2smw.instruments.record import record

    part = song.parts[0]
    part = replace(part, source=replace(part.source, end=441))  # 10 ms, shorter than a loop

    def strike(log):
        time = np.arange(round(log.length * emulator.SNES_RATE / 44100)) / emulator.SNES_RATE
        wave = np.sin(2 * np.pi * 220 * time) * np.exp(-12 * np.maximum(time - part.held, 0))
        return np.column_stack([wave, wave])

    monkeypatch.setattr(emulator, 'render', strike)
    part = replace(part, audio=strike(SimpleNamespace(length=22050)).mean(1).astype('f'))
    bank = record(replace(song, parts=[part]))
    sound, ring = bank.instruments[0].sample, bank.lasts[part] - part.held
    assert sound.loop is None and ring > part.held
    assert len(sound.wave) / sound.rate == pytest.approx(part.held + ring, abs=brr.BLOCK / sound.rate)
    tail = sound.wave[round((part.held + ring / 2) * sound.rate):]
    assert abs(tail).max() > brr.PEAK / 2
    cut = replace(part, audio=part.audio[:round(part.held * emulator.SNES_RATE)])  # the next attack comes at the key-off
    assert record(replace(song, parts=[cut])).lasts[cut] == part.held


def test_simultaneous_voices(song, bank):
    a = song.parts[0]
    b = replace(a, source=replace(a.source, voice=1))
    timing = replace(beat.place(song), starts={a: 0, b: 0})
    lines = channels.assign(timing, replace(bank, numbers={a: 0, b: 0}))
    assert [line[0].part for line in lines] == [a, b]


def test_ring_over_bar_and_cut_at_attack(song, bank):
    timing = beat.Beat(0.01, {}, 192, None)
    a, b = song.parts[:2]
    bank = replace(bank, lasts={a: a.held + .1, b: b.held + .1})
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
    rise = volume._commands(volume._levels(25, np.linspace(2, 7, 40) ** 2, 1))
    assert len(rise) == 2 and rise[1].ticks > 1
    drop = volume._commands(volume._levels(20, np.repeat([40, 10], 10), 1))
    assert drop[-1].volume < drop[0].volume
    assert drop[-1].at == 10


def test_quiet_fade_uses_both_register_levels():
    loud, soft = [volume._commands(volume._levels(level, np.array([level]), 1))[0].volume for level in (3, 2)]
    assert list(volume.REGISTERS[soft:loud + 1]).count(3) > 1
    assert list(volume.REGISTERS[soft:loud + 1]).count(2) > 1


def test_song_gain_targets_active_blocks_and_respects_both_peaks():
    mix = np.repeat([.02, .02, .0001, .02], volume.BLOCK * 2).reshape(-1, 2)
    gain = volume._gain(mix, 10)
    assert 20 * np.log10(.02 * gain) == pytest.approx(-22.7)
    loud = volume.STEPS[-1] / 3
    assert volume._gain(mix, loud) * loud == pytest.approx(volume.STEPS[-1])
    assert 20 * np.log10(.02 * volume._gain(mix, 1000)) == pytest.approx(-25.8)
    mix[-1, 0] = .8
    assert volume._gain(mix, 1000) * .8 == pytest.approx(1)


def test_brief_strike_hears_the_slow_attack(song, bank):
    timing = beat.Beat(.01, {}, 192, None)
    item = bank.instruments[0]
    part = song.parts[0]
    time = np.arange(len(part.audio)) / volume.SNES_RATE
    tone = np.sin(2 * np.pi * item.tuning.hz * time)
    wave = tone * np.minimum(1, time / volume.WINDOW) * brr.PEAK
    item = replace(item, sample=replace(item.sample, wave=wave, rate=volume.SNES_RATE, loop=None))
    # A slightly earlier onset in the game makes the first 10 ms unrepresentative.
    part = replace(part, audio=tone * np.minimum(1, (time + .005) / volume.WINDOW))
    brief = replace(part, source=replace(part.source, end=441))
    short, long = [volume._measure(lengths.Written(p, 0, 0, 26), item, timing, volume._mix([p])) for p in (brief, part)]
    assert abs(20 * np.log10(short[0] / long[0])) <= volume.SAME
    assert short[1].tolist() == [short[0]]


def test_one_extreme_moment_only_saturates_its_own_register(song, bank, monkeypatch):
    part = song.parts[0]
    part = replace(part, audio=np.full(volume.BLOCK, .02),
                   source=replace(part.source, sides=((0, volume.Speakers.BOTH),)))
    note = lengths.Written(part, 0, 0, 40)
    curve = np.full(40, 10.)
    curve[20] = 1000
    monkeypatch.setattr(volume, '_measure', lambda *args: (10., curve))
    changes = volume.volumes([[note]], bank, beat.Beat(.01, {}, 192, None))[note]
    registers = [volume.REGISTERS[c.volume] for c in changes]
    usual = round(10 * volume.TARGET / .02)
    assert registers[:2] == [usual, volume.STEPS[-1]] and len(registers) == 3
    assert abs(20 * np.log10(registers[2] / usual)) <= volume.CHANGE


def test_bend_and_vibrato(song, bank):
    a = song.parts[0]
    source = replace(a.source, pitches=((0, 220), (4410, 440)), lfo=8, patch=replace(a.source.patch, vibrato=4))
    note = lengths.Written(replace(a, source=source), 0, 0, 30)
    bank = replace(bank, lasts={note.part: .3})
    data = pitch.pitches([[note]], bank, beat.Beat(0.01, {}, 192, None))[note]
    first, slide = data.bends
    assert slide.at == 10 and slide.key == first.key + 12
    assert data.vibrato and all(0 < n < 256 for n in data.vibrato)
    short = replace(note, ticks=12)
    assert pitch.pitches([[short]], bank, beat.Beat(0.01, {}, 192, None))[short].vibrato is None
    bank = replace(bank, lasts={note.part: .1})  # written longer than it is heard
    assert pitch.pitches([[note]], bank, beat.Beat(0.01, {}, 192, None))[note].vibrato is None


def test_tempo_change_and_crossing_note(song):
    points = [*range(0, 32 * 6, 6), *(32 * 6 + i * 8 for i in range(32))]
    parts = [replace(song.parts[0], start=t * song.frame) for t in points]
    clock = beat.place(replace(song, parts=parts))
    (change, tick), = clock.changes
    assert tick / clock.tick == pytest.approx(8 / 6)
    seconds = clock.seconds(change - 12, 24)
    assert seconds == pytest.approx(14 * clock.frame)
    assert clock.ticks(change - 12, seconds) == 24


def test_channels_keep_loudest_and_lend_silence(song, bank):
    a = song.parts[0]
    parts = [replace(a, source=replace(a.source, voice=i), audio=a.audio * (i + 1)) for i in range(9)]
    later = replace(parts[0], start=44100)
    starts = {**dict.fromkeys(parts, 0), later: 96}
    bank = replace(bank, numbers=dict.fromkeys(starts, 0), lasts=dict.fromkeys(starts, .3))
    lines = channels.assign(beat.Beat(.01, starts, 192, None), bank)
    assert len(lines) == 8
    assert {line[0].part for line in lines} == set(parts[1:])
    assert any(line[-1].part == later for line in lines)


def test_release_cannot_move_the_volume(song, bank):
    part = song.parts[0]
    tail = part.audio.copy()
    tail[len(tail) // 2:] = 1
    note = lengths.Written(part, 0, 0, 48)
    other = replace(note, part=replace(part, audio=tail))
    timing = beat.Beat(.01, {}, 192, None)
    a, b = [volume._measure(n, bank.instruments[0], timing, volume._mix([n.part])) for n in (note, other)]
    assert a[0] == b[0]
    np.testing.assert_array_equal(a[1], b[1])


def test_audible_tremolo(song):
    a = song.parts[0]
    ops = [list(op) for op in a.source.patch.operators]
    ops[3][3] |= 0x80
    patch = replace(a.source.patch, operators=tuple(map(tuple, ops)), tremolo=3)
    note = lengths.Written(replace(a, source=replace(a.source, patch=patch, lfo=8)), 0, 0, 100)
    timing = beat.Beat(.01, {}, 192, None)
    assert volume._tremolo(note, timing, np.ones(100))[0] is None
    wave = 10 ** (np.cos(2 * np.pi * np.arange(100) * 10 / 256) * 4 / 20)
    assert volume._tremolo(note, timing, wave)[0][1] == 10


def test_periodic_drum_repeats_one_turn(renders):
    from gen2smw.instruments.record import _drum
    from gen2smw.reading.drums import Drum

    drum = Drum(bytes([0, 255] * 80), 8000, repeats=True)
    sample = _drum(drum)
    assert len(renders) == 1 and sample.loop == 0
    assert len(sample.wave) / sample.rate == pytest.approx(drum.seconds)


def test_wide_range_can_use_a_transposed_root():
    from gen2smw.instruments.tuning import tune, LOWEST, HIGHEST

    bottom, top = 82.4, 82.4 * 2 ** (65 / 12)
    tuning = tune(12000, 440, [bottom, 440, top])
    assert LOWEST <= tuning.pitch(bottom) < tuning.pitch(top) <= HIGHEST


def test_software_vibrato_and_slide():
    frames = np.arange(64)
    swing = 60 + .4 * (1 - abs(frames % 12 - 6) / 3)
    onset, centre, wait, hz, depth = pitch._vibrato(frames / 60, swing, 1 / 60)
    assert onset == 0 and centre == pytest.approx(60)
    assert hz == pytest.approx(5) and depth == pytest.approx(.4)
    first, move = pitch._slides(frames, 60 - 7 * frames / 63)
    assert first.key == 60 and move.key == 53 and move.ticks == 63


def test_each_note_lasts_as_long_as_it_sounds(song):
    from gen2smw.instruments.record import _lasts

    part = song.parts[0]
    time = np.arange(16000) / 32000

    def lasts(level):
        return _lasts(replace(part, audio=(np.sin(2 * np.pi * 220 * time) * level).astype('f')))
    fades = [lasts(np.exp(-fall * np.maximum(time - part.held, 0))) for fall in (10, 40)]
    assert fades[0] - part.held == pytest.approx(.09, abs=.015)  # 8 dB at 87 dB/s
    assert fades[1] - part.held == pytest.approx(.02, abs=.015)
    assert lasts(time < .1) == pytest.approx(.1, abs=.015)  # ends by itself
    assert _lasts(replace(part, audio=part.audio[:round(part.held * 32000)])) == part.held  # the next attack


def test_a_brief_note_stays_brief(song, bank):
    from gen2smw.instruments.record import _lasts, STEP

    part = song.parts[0]
    frame, time = song.frame / 44100, np.arange(16000) / 32000
    tone = np.sin(2 * np.pi * 220 * time)
    for held in (frame, 2 * frame, 6 * frame):
        note = replace(part, source=replace(part.source, end=part.source.start + round(held * 44100)),
                       audio=(tone * np.exp(-92 * np.maximum(time - held, 0))).astype('f'))
        assert _lasts(note) == pytest.approx(held + .01, abs=STEP)  # 8 dB at 800 dB/s

    timing = beat.Beat(.0088, {}, 192, None, frame)
    line = [channels.Play(part, 0, 0), channels.Play(song.parts[1], 24, 0)]
    first, _ = lengths.lengths([line], timing, replace(bank, lasts=dict.fromkeys(song.parts, .02)))[0]
    assert abs(first.sounds * timing.tick - lengths.LATE - .02) <= lengths.NOTICED  # an eighth can't be let go of as soon as that


def test_adjacent_pitch_changes():
    changes = pitch._slides(np.arange(3), np.array([60., 65., 62.]))
    assert [(b.at, b.key) for b in changes] == [(0, 60), (1, 65), (2, 62)]


def test_pitch_leaves_a_tick_to_close_before_a_section_jump(song, bank):
    part = song.parts[0]
    source = replace(part.source, pitches=((0, 220), (192 * 441, 440), (200 * 441, 880)))
    note = lengths.Written(replace(part, source=source), 0, 0, 193)
    path = pitch.pitches([[note]], replace(bank, lasts={note.part: 2}), beat.Beat(.01, {}, 192, None))[note]
    first, last = path.bends
    assert last.at == 191 and last.key == first.key + 12


def test_rounding_keeps_attacks_on_their_side_of_the_loop(song):
    # The loop is just before a grid attack; neither may round across the other.
    parts = [replace(song.parts[0], start=i * 22050 + (100 if i >= 8 else 0)) for i in range(32)]
    loop = range(8 * 22050 + 50, 32 * 22050 + 50)
    timing = beat.place(replace(song, parts=parts, loop=loop))
    assert all((part.start < loop.start) == (at < timing.loop.start) for part, at in timing.starts.items())
