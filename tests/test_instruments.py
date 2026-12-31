import math
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from build_vgm import A4, KEY_OFF, KEY_ON, SPEAKERS_ON, fm, vgm_file, wait

from gen2smw.emulator import SNES_RATE
from gen2smw.instruments import carried, changing, interpolation, listen, record, slid
from gen2smw.instruments.brr import Brr
from gen2smw.instruments.changing import split_changes, with_all_changes
from gen2smw.instruments.envelope import Envelope
from gen2smw.instruments.group import as_loud
from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.make import record_song
from gen2smw.instruments.own_loudness import find_louder
from gen2smw.instruments.record import pitch_ranges
from gen2smw.instruments.room import Recording, fit
from gen2smw.instruments.sample import Sample, TooLoudError, decibels_per_second, looped, whole
from gen2smw.instruments.slides import fit as fit_slides
from gen2smw.instruments.split import split
from gen2smw.instruments.strikes import split_strikes
from gen2smw.instruments.tuning import HIGHEST, LOWEST, REACH, RECORDED_PITCH, dsp_pitch, tune
from gen2smw.instruments.volume import STEP
from gen2smw.reading import vgm
from gen2smw.reading.fm_notes import Before, Note, frequency, midi
from gen2smw.reading.held_sound import Change
from gen2smw.reading.song import Song, moved, read_song
from gen2smw.reading.vgm import RATE
from gen2smw.reading.vibrato import Vibrato
from gen2smw.reading.ym2612 import LFO_SPEEDS, Patch
from gen2smw.score.bends import pitch_and_bend
from gen2smw.score.notation import FULL_GATE, SIXTEENTH, Event
from gen2smw.score.tempo import FASTEST
from gen2smw.song_file.pitches import written_pitches


def decode(data: bytes) -> np.ndarray:
    """Plays BRR the way the SNES does, without its two-byte header."""
    filters = (0, 0), (15 / 16, 0), (61 / 32, -15 / 16), (115 / 64, -13 / 16)
    samples = [0.0, 0.0]
    for start in range(2, len(data), 9):
        header, *steps = data[start:start + 9]
        last, before = filters[header >> 2 & 3]
        for step in (nibble for pair in steps for nibble in (pair >> 4, pair & 15)):
            signed = step - 16 if step > 7 else step
            samples.append(signed * 2 ** (header >> 4) / 2 + last * samples[-1] + before * samples[-2])
    return np.array(samples[2:])


def played(data: bytes, count: int) -> np.ndarray:
    """So many samples of BRR as the S-DSP plays them: round the loop, in whole numbers that wrap around."""
    loop, samples, start = int.from_bytes(data[:2], "little"), [0, 0], 2
    while len(samples) < count + 2:
        header, *steps = data[start:start + 9]
        for step in (nibble for pair in steps for nibble in (pair >> 4, pair & 15)):
            last, before = samples[-1], samples[-2]
            guess = (0, last + (-last >> 4), 2 * last + (-3 * last >> 5) - before + (before >> 4),
                     2 * last + (-13 * last >> 6) - before + (3 * before >> 4))[header >> 2 & 3]
            sample = max(min(guess + ((step - 16 if step > 7 else step) << (header >> 4) >> 1), 32767), -32768)
            samples.append((sample + 16384) % 32768 - 16384)
        start = 2 + loop if header & 1 else start + 9
    return np.array(samples[2:count + 2], float)


def test_an_encoded_sample_sounds_like_the_original() -> None:
    time = np.arange(1600) / SNES_RATE
    wave = 10000 * np.sin(2 * np.pi * 440 * time) + 2000 * np.sin(2 * np.pi * 3000 * time)
    noise = decode(bytes(Brr(wave))) - wave
    assert np.std(noise) < 0.02 * np.std(wave)


def test_the_model_of_the_s_dsp_mixes_samples_as_it_does() -> None:
    assert (interpolation.SHARES[[0, 128, 255]] * 2048).round().tolist() == [[370, 1305, 374, 0], [56, 965, 969, 58], [0, 374, 1305, 370]]


def test_a_loop_is_marked_in_the_sample() -> None:
    data = bytes(Brr(np.zeros(64), loop=32))
    assert int.from_bytes(data[:2], "little") == 2 * 9  # the block it goes back to, in bytes
    assert [header & 3 for header in data[2::9]] == [2, 2, 2, 3]


def test_a_loop_sounds_like_the_original_every_time_it_plays() -> None:
    """The decoder comes back to the loop's start from its end, not from the samples before the loop."""
    wave = 6000 * np.sin(2 * np.pi * np.arange(-400, 48) / 12)
    heard = played(bytes(Brr(wave, loop=400)), 400 + 12 * 48)[400:].reshape(12, 48)
    assert (np.std(heard - wave[400:], axis=1) < 0.05 * np.std(wave)).all()


@pytest.mark.parametrize(("hz", "ratio", "depth"), [(440.0, 2, 1), (311.0, 1, 3)])
def test_a_bright_loop_does_not_fall_apart_when_it_repeats(hz: float, ratio: int, depth: int) -> None:
    """Its samples are coarse, so the decoder comes back to its start from far off."""
    time = np.arange(2 * SNES_RATE) / SNES_RATE
    wave = 0.2 * np.sin(2 * np.pi * hz * time + depth * np.sin(2 * np.pi * ratio * hz * time))
    sample = looped(wave, hz, longest=1.5, gain=1.0, top=9600)
    loop = sample.samples[sample.loop:]
    heard = played(bytes(sample.data), len(sample.samples) + 11 * len(loop))[sample.loop:].reshape(12, -1)
    assert (np.std(heard - loop, axis=1) < 0.1 * np.std(loop)).all()


def cents_off(written: int, multiplier: int, rate: float) -> float:
    """How much faster or slower than `rate` AddmusicK plays a sample."""
    return 1200 * math.log2(dsp_pitch(written, multiplier) / RECORDED_PITCH * SNES_RATE / rate)


def test_o4_c_is_middle_c() -> None:
    """With a multiplier of 4, for a sample with 64 samples per cycle."""
    assert cents_off(60, 0x400, 64 * 261.63) == pytest.approx(0, abs=5)


@pytest.mark.parametrize(("lowest", "highest"), [(100, 107), (10, 20), (35, 95)])
def test_notes_that_addmusick_does_not_have_are_written_where_it_does(lowest: int, highest: int) -> None:
    rates = {pitch: 48 * frequency(pitch) for pitch in (lowest, highest)}
    _, raised = tune(rates, Counter(rates), highest)
    assert LOWEST <= lowest + raised < highest + raised <= HIGHEST


@pytest.mark.parametrize("lowest", [24, 45, 60])
def test_an_instrument_is_in_tune(lowest: int) -> None:
    rates = {pitch: 48 * frequency(pitch) for pitch in range(lowest, lowest + 18)}
    multiplier, raised = tune(rates, Counter(rates), max(rates))
    for pitch, rate in rates.items():
        assert abs(cents_off(pitch + raised, multiplier, rate)) < 10


@pytest.mark.parametrize("pitches", [
    [57.12, 69.12],  # the Genesis can only play a few pitches between two very low semitones
    [61, 62, 63, 64, 66, 68, 61.61, 61.61, 66.7, 66.7, 68.8, 68.8],  # some have a vibrato that isn't around the note
])
def test_notes_between_two_semitones_and_those_on_one_are_both_in_tune(pitches: list[float]) -> None:
    notes = [replace(NOTE, pitches=((0, frequency(pitch)),)) for pitch in pitches]
    multiplier, raised, has_one_pitch, keys = record.tune_to_notes(notes, 0.0, 440.0, 32000)
    instrument = Instrument(Sample(b"", 32000, 200, 0), multiplier, raised, has_one_pitch, keys=keys)
    for note, pitch in zip(notes, pitches):
        heard, _ = pitch_and_bend(note, instrument, 0.0, SimpleNamespace(frame=1 / 60), 0, 48)
        [written] = written_pitches(Event(0, 48, FULL_GATE, 0, heard), instrument)
        rate = dsp_pitch(written.key, multiplier, written.fraction) / RECORDED_PITCH * SNES_RATE
        assert 1200 * math.log2(rate / (32000 * frequency(pitch) / 440)) == pytest.approx(0, abs=8)


def test_a_vibrato_that_would_be_rounded_away_is_written_an_octave_higher() -> None:
    rates = {42: 10 * dsp_pitch(42, 256) / RECORDED_PITCH * SNES_RATE}
    assert [tune(rates, Counter(rates), 42, vibrato)[1] for vibrato in (0.0, 3.4)] == [0, 12]


def test_a_low_note_that_bends_less_than_a_semitone_is_written_higher() -> None:
    """AddmusicK can only bend o2 d by an eighth of a semitone at a time, but o3 d by half of that."""
    rates = {pitch: 48 * frequency(pitch) for pitch in (37.49, 38)}
    alone, bent = (tune({38: rates[38]}, Counter([38]), 38, bends=bends) for bends in ({}, {37.49: rates[37.49]}))
    assert (alone[1], bent[1]) == (0, 12)


@pytest.mark.parametrize(("key", "ticks"), [(38, 9), (60, 8)])
def test_a_small_vibrato_of_a_low_note_does_not_start_too_soon(key: int, ticks: int) -> None:
    vibrato = Vibrato(hz=5.56, cents=6.7, wait=0.09)
    instrument = Instrument(Sample(b"", 32000, 200, 0), 0x585, 0, keys=frozenset([key]), vibrato=vibrato)
    assert instrument.wait(0.0112) == ticks


def test_a_loop_fades_as_the_whole_note_does() -> None:
    """This one only starts to fade after more than a second."""
    time = np.arange(3 * SNES_RATE) / SNES_RATE
    wave = 0.1 * np.sin(2 * np.pi * 440 * time) * 10 ** (-10 * np.maximum(time - 1.2, 0) / 20)
    assert looped(wave, 440.0, longest=1.1, gain=1.0, top=9600).sustain_rate == 0
    assert looped(wave, 440.0, longest=3.0, gain=1.0, top=9600).sustain_rate > 0


PATCH = Patch(algorithm=0, feedback=1, vibrato=0, tremolo=0, operators=((0,) * 7,) * 4)
NOTE = Note(0, 0, 2 * RATE, ((0, 440.0),), 4, PATCH, 0, 0)  # two seconds long; the stand-in for the emulator holds it


def play(monkeypatch: pytest.MonkeyPatch, volume: Callable[[np.ndarray, Note], np.ndarray]) -> None:
    """Let the emulator play every note with a volume that depends on the time."""
    listen.game_levels.cache_clear()

    def render(note: Note, held: float, seconds: float) -> np.ndarray:
        time = np.arange(round(seconds * SNES_RATE)) / SNES_RATE
        return 0.1 * np.sin(2 * np.pi * note.hz * time) * volume(time, note) * (time < held)

    monkeypatch.setattr(record, "render_note", render)
    monkeypatch.setattr(listen, "render_note", render)


@pytest.mark.parametrize("cents, heard", [((8, 8), 8), ((8, -8), 0), ((2, 2), 0)])
def test_a_note_is_as_high_as_the_chip_plays_it(monkeypatch: pytest.MonkeyPatch, cents: tuple[int, int], heard: int) -> None:
    """Its operators can all be a bit too high. Usually some are too low instead."""
    def detuned(note: Note, held: float, seconds: float) -> np.ndarray:
        time = np.arange(round(seconds * SNES_RATE)) / SNES_RATE
        return sum(0.1 * np.sin(2 * np.pi * note.hz * times * 2 ** (each / 1200) * time) for times, each in zip((2, 3), cents)
                   ) * (time < held)

    for module in (record, listen):
        monkeypatch.setattr(module, "render_note", detuned)
    listen.game_levels.cache_clear()
    sample = record.fm_instrument([replace(NOTE, end=2 * RATE)], tuning=0.0, gain=1.0, top=9600).sample
    turns = sample.rate / NOTE.hz / 8
    assert 1200 * math.log2(turns / round(turns)) == pytest.approx(heard, abs=1)


def test_a_sound_that_swells_while_it_is_held_slides(monkeypatch: pytest.MonkeyPatch) -> None:
    play(monkeypatch, lambda time, note: np.interp(time, (0, 1.4), (0.1, 1)))
    [group] = split([[NOTE]], tuning=0.0, gain=1.0, top=9600)
    start, first, *_ = group.instrument.slides
    assert group.off <= 1 and start.share < first.share


def test_a_sound_that_slides_far_fades_like_the_slide(monkeypatch: pytest.MonkeyPatch) -> None:
    play(monkeypatch, lambda time, note: 10 ** (-10 * time * (len(note.pitches) > 1) / 20))
    [group] = split([[replace(NOTE, pitches=((0, 440.0), (RATE, 880.0)))]], tuning=0.0, gain=1.0, top=9600)
    level = listen.our_levels(group.instrument, listen.alone(NOTE), tuning=0.0)
    assert level[20] - level[170] == pytest.approx(15, abs=3)


def test_a_sound_that_fades_at_two_speeds_has_an_envelope_instead_of_slides(monkeypatch: pytest.MonkeyPatch) -> None:
    play(monkeypatch, lambda time, note: 10 ** (np.interp(time, (0, 0.5, 2), (0, -14, -20)) / 20))
    [group] = split([[NOTE]], tuning=0.0, gain=1.0, top=9600)
    envelope = group.instrument.sample.envelope
    assert group.off <= 1 and not group.instrument.slides
    assert decibels_per_second(2 * envelope.decay + 16) == pytest.approx(-28, abs=5)
    assert decibels_per_second(envelope.sustain_rate) == pytest.approx(-4, abs=1)


def test_a_release_starts_after_the_first_fall_of_the_envelope() -> None:
    """The S-DSP goes on falling to the sustain level at the first speed when the other one changes."""
    sample = Sample(b"", 32000, 200, 0, decay=0, sustain_level=3)  # it's there after about 0.3 s
    instrument = Instrument(sample, 0x0400, 0, release=20)
    samples = [3200, 6400, 12800, 16000]
    let_go, held = (instrument.envelope(16001, let_go=let_go)[samples] for let_go in (0.1, 1))
    assert (let_go[:2] == held[:2]).all() and (let_go[2:] < held[2:]).all()


def test_a_slide_fits_the_longest_note_though_the_recorded_one_is_cut_off(monkeypatch: pytest.MonkeyPatch) -> None:
    play(monkeypatch, lambda time, note: np.interp(time, (0, 1.4), (0.1, 1)))
    short = replace(NOTE, end=RATE // 10, cut=RATE // 8)
    instrument = record.sliding_fm_instrument([NOTE, short], tuning=0.0, gain=1.0, top=9600)
    assert instrument.slides[-1].start + instrument.slides[-1].seconds > 0.3


def test_a_volume_never_slides_for_longer_than_addmusick_can_count() -> None:
    wanted, own = np.interp(np.arange(0, 6, STEP), (0, 3, 4, 6), (-20, 0, 0, -20)), np.zeros(round(6 / STEP))
    slides = fit_slides(wanted, own, 2)
    shortest_tick = FASTEST / SIXTEENTH
    assert slides and all(max(slide.start, slide.seconds) / shortest_tick <= 255 for slide in slides)


def test_a_slide_that_you_would_hardly_hear_is_left_out() -> None:
    seconds = np.arange(0, 1, STEP)
    own = np.zeros(len(seconds))
    assert not fit_slides(np.interp(seconds, (0, 1), (0, 0.4)), own, 2)
    [start, later] = fit_slides(np.interp(seconds, (0, 0.5, 1), (0, 0.2, 12)), own, 2)
    assert later.start == pytest.approx(0.5, abs=0.1) and later.share > start.share


def test_a_loop_has_the_tone_of_the_whole_note(monkeypatch: pytest.MonkeyPatch) -> None:
    listen.game_levels.cache_clear()

    def render(note: Note, held: float, seconds: float) -> np.ndarray:
        time = np.arange(round(seconds * SNES_RATE)) / SNES_RATE
        overtone = np.sin(2 * np.pi * 3 * note.hz * time) * np.interp(time, (0.2, 0.3), (1, 0))
        return 0.1 * (np.sin(2 * np.pi * note.hz * time) + overtone) * (time < held)

    monkeypatch.setattr(record, "render_note", render)
    monkeypatch.setattr(listen, "render_note", render)
    [group] = split([[NOTE]], tuning=0.0, gain=1.0, top=9600)
    assert group.tone_off < group.smaller.tone_off - 1


def test_notes_far_apart_get_two_samples_if_the_tone_does_not_go_up_with_them(monkeypatch: pytest.MonkeyPatch) -> None:
    listen.game_levels.cache_clear()

    def render(note: Note, held: float, seconds: float) -> np.ndarray:
        time = np.arange(round(seconds * SNES_RATE)) / SNES_RATE
        overtones = sum(np.sin(2 * np.pi * number * note.hz * time) for number in range(2, 9) if number * note.hz < brightest)
        return 0.05 * (np.sin(2 * np.pi * note.hz * time) + overtones) * (time < held)

    monkeypatch.setattr(record, "render_note", render)
    monkeypatch.setattr(listen, "render_note", render)
    notes = [replace(NOTE, pitches=((0, hz),)) for hz in (220.0, 880.0)]
    brightest = 1000
    assert len(split([notes], tuning=0.0, gain=1.0, top=9600)) == 2
    brightest = math.inf
    listen.game_levels.cache_clear()
    assert len(split([notes], tuning=0.0, gain=1.0, top=9600)) == 1


@pytest.mark.parametrize(("brightest", "instruments"), [(math.inf, 1), (1000, 2)])
def test_notes_in_other_ranges_share_an_instrument_if_it_has_their_tone(monkeypatch: pytest.MonkeyPatch, brightest: float,
                                                                        instruments: int) -> None:
    """The game plays nothing above `brightest` Hz. A sample of the low notes would do that in the high ones."""
    listen.game_levels.cache_clear()

    def render(note: Note, held: float, seconds: float) -> np.ndarray:
        time = np.arange(round(seconds * SNES_RATE)) / SNES_RATE
        turns = [2 * np.pi * number * note.hz * time for number in range(1, 9) if number * note.hz < brightest]
        return 0.05 * sum(map(np.sin, turns)) * (time < held)

    monkeypatch.setattr(record, "render_note", render)
    monkeypatch.setattr(listen, "render_note", render)
    ranges = [[replace(NOTE, start=start, end=start + RATE, pitches=((start, hz),))]
              for start, hz in ((0, 220.0), (RATE, 880.0))]
    assert len(split(ranges, tuning=0.0, gain=1.0, top=9600)) == instruments


def test_an_instrument_is_as_loud_as_most_of_its_notes(monkeypatch: pytest.MonkeyPatch) -> None:
    """It's recorded from the longest one, which is much softer here."""
    play(monkeypatch, lambda time, note: np.full(len(time), 0.8 if note.hz < 300 else 1))
    low, high = replace(NOTE, end=3 * RATE, pitches=((0, 220.0),)), [replace(NOTE, start=n) for n in range(9)]
    [group] = split([[low, *high]], tuning=0.0, gain=1.0, top=9600)
    assert listen.too_loud(group.instrument, high, tuning=0.0, gain=1.0) == pytest.approx(0, abs=0.7)


def test_soft_high_notes_are_as_loud_as_in_the_game_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """The low ones come more often, so the instrument that they share is as loud as those."""
    play(monkeypatch, lambda time, note: np.full(len(time), 1 if note.hz < 300 else 0.77))
    low = [replace(NOTE, start=n * RATE, end=(n + 1) * RATE, pitches=((n * RATE, 220.0),)) for n in range(9)]
    high = replace(NOTE, start=9 * RATE, end=10 * RATE, pitches=((9 * RATE, 440.0),), attenuation=8)
    [usual, soft], played = record_song(Song(10.0, {0: [*low, high]}, ()), gain=1.0).instruments()
    assert usual.sample.data == soft.sample.data and [number for _, number in played[0]] == [0] * 9 + [1]
    # AddmusicK squares v. One is 8 steps of 0.75 dB softer, and what it plays is as well.
    assert 40 * np.log10(soft.volume / usual.volume) == pytest.approx(-8 * 0.75 + 20 * np.log10(0.77), abs=0.8)


def test_the_notes_of_a_sound_that_changes_too_often_for_slides_correct_its_volume(
        monkeypatch: pytest.MonkeyPatch) -> None:
    play(monkeypatch, lambda time, note: np.where(time % 0.5 < 0.25, 1, 0.1))
    [instrument], _ = record_song(Song(3.0, {0: [NOTE]}, ()), gain=1.0).instruments()
    loud, soft, loud_again = instrument.corrected_by(np.array([0.12, 0.38, 0.62]))
    assert not instrument.slides
    assert (loud - soft, loud_again - soft) == (pytest.approx(20, abs=3), pytest.approx(20, abs=3))


OTHER = replace(PATCH, algorithm=7)


def play_overtone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the emulator play a note with an overtone while it has the OTHER patch."""
    listen.game_levels.cache_clear()
    changing._held.cache_clear()

    def render(note: Note, held: float, seconds: float) -> np.ndarray:
        time = np.arange(round(seconds * SNES_RATE)) / SNES_RATE
        starts = [(change.after - note.since) / RATE for change in note.instruments]
        now = np.searchsorted(starts, time, "right").clip(1) - 1
        has_overtone = np.array([change.patch.algorithm == 7 for change in note.instruments])[now]
        softer = 10 ** (-0.75 * np.array([change.softer for change in note.instruments])[now] / 20)
        wave = np.sin(2 * np.pi * note.hz * time) + np.sin(2 * np.pi * 3 * note.hz * time) * has_overtone
        return 0.1 * wave * softer * (time < held)

    for module in (record, listen, changing):
        monkeypatch.setattr(module, "render_note", render)


def sliding(hz: float, octaves: float) -> Note:
    """Two seconds long, and it gets this much higher until its end."""
    return replace(NOTE, pitches=tuple((time, hz * 2 ** (octaves * time / NOTE.end)) for time in range(0, NOTE.end, 735)))


def play_slides(monkeypatch: pytest.MonkeyPatch, fades: float) -> None:
    """Let the emulator play notes that slide. They have an overtone that gets softer by so many dB each second."""
    def render(note: Note, held: float, seconds: float) -> np.ndarray:
        time = np.arange(round(seconds * SNES_RATE)) / SNES_RATE
        starts, pitches = np.array(note.pitches).T
        hz = pitches[np.searchsorted((starts - note.start) / RATE, time, "right") - 1]
        turns = 2 * np.pi * np.cumsum(hz) / SNES_RATE
        return 0.1 * (np.sin(turns) + np.sin(3 * turns) * 10 ** (-fades * time / 20)) * (time < held)

    listen.game_levels.cache_clear()
    for module in (record, listen, slid):
        monkeypatch.setattr(module, "render_note", render)


@pytest.mark.parametrize(("fades", "loops"), [(12, [None, None]), (0, [True])])
def test_notes_that_slide_far_while_their_tone_changes_have_a_recording_of_each_slide(
        monkeypatch: pytest.MonkeyPatch, fades: float, loops: list) -> None:
    play_slides(monkeypatch, fades)
    down, lower, up = sliding(440.0, -2), sliding(415.3, -2), sliding(220.0, 1)
    groups = split([[down, lower, up]], tuning=0.0, gain=1.0, top=9600)
    assert [group.instrument.sample.loop and True for group in groups] == loops
    for group in groups:
        for note in group.notes:
            assert listen.tone_off(group.instrument, [note], tuning=0.0, gain=1.0) < 2
    if fades:
        assert sorted(len(group.notes) for group in groups) == [1, 2]
        assert all(len(group.smaller.instrument.sample.data) < len(group.instrument.sample.data) for group in groups)


def test_a_slide_that_doesnt_fit_gets_the_shortest_sample_there_is(monkeypatch: pytest.MonkeyPatch) -> None:
    play_slides(monkeypatch, 12)
    recorded = record_song(Song(2.0, {0: [sliding(440.0, -2)]}, (), None), 1.0)
    options = [recorded.recordings[0]]
    while options[-1].smaller:
        options.append(options[-1].smaller)
    sizes = [len(option.instrument.sample.data) for option in options]
    assert len(sizes) > 2 and sizes == sorted(sizes, reverse=True)
    [instrument], _ = recorded.instruments(room=sizes[-1])
    assert len(instrument.sample.data) <= sizes[-1]


def test_slides_that_dont_fit_go_back_to_the_instrument_of_the_other_notes(monkeypatch: pytest.MonkeyPatch) -> None:
    play_slides(monkeypatch, 12)
    steady = [sliding(440.0, 0), sliding(330.0, 0)]
    recorded = record_song(Song(8.0, {0: [*steady, sliding(440.0, -2), sliding(440.0, -1)]}, (), None), 1.0)
    everything, _ = recorded.instruments()
    small, _ = recorded.instruments(room=600)
    assert (len(everything), len(small)) == (3, 1)


def test_a_note_with_another_tone_after_a_while_goes_on_as_another(monkeypatch: pytest.MonkeyPatch) -> None:
    play_overtone(monkeypatch)
    after = RATE // 2
    first, second = split_changes({0: [replace(NOTE, changes=(Change(after, OTHER, 0),))]})[0]
    assert (first.patch, first.end, first.changes) == (PATCH, after, ())
    assert (second.patch, second.start, second.end, second.changes) == (OTHER, after, NOTE.end, ())
    assert second.strikes_again and not first.strikes_again


def test_a_change_right_after_the_start_is_in_the_recording(monkeypatch: pytest.MonkeyPatch) -> None:
    play_overtone(monkeypatch)
    after = RATE // 10
    voices = {0: [replace(NOTE, changes=(Change(after, OTHER, 0),))]}
    [note] = split_changes(voices)[0]
    assert [change.after for change in note.changes] == [after]
    [instrument], _ = record_song(Song(3.0, voices, ()), gain=1.0).instruments()
    assert instrument.sample.loop / instrument.sample.rate > 0.1


def test_a_change_that_you_cannot_hear_does_not_count(monkeypatch: pytest.MonkeyPatch) -> None:
    play_overtone(monkeypatch)
    same = replace(PATCH, feedback=2)
    [note] = split_changes({0: [replace(NOTE, changes=(Change(RATE // 2, same, 0),))]})[0]
    assert not note.changes


def test_only_notes_that_are_long_enough_need_a_recording_with_a_change(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same goes for one that is let go before it."""
    changes = Change(RATE // 10, OTHER, 0), Change(RATE // 5, PATCH, 0)
    longest, longer = (replace(NOTE, changes=changes[:count]) for count in (2, 1))
    shorter, longer = replace(NOTE, end=RATE // 20), replace(longer, end=RATE // 6)
    assert set(with_all_changes([shorter, longest, longer]).values()) == {changes}
    assert with_all_changes([NOTE, longest]) == {NOTE: (), longest: changes}


def test_a_volume_that_many_notes_have_is_in_their_recording(monkeypatch: pytest.MonkeyPatch) -> None:
    play_overtone(monkeypatch)
    fading = [replace(NOTE, start=start * 3 * RATE, end=(3 * start + 2) * RATE, volumes=((0, 0), (RATE, 8)),
                      pitches=((start * 3 * RATE, 440.0),)) for start in range(4)]
    alike, few = (split_changes({0: notes})[0] for notes in (fading, fading[:2]))
    assert [change.softer for change in alike[0].changes] == [0, 8] and not alike[0].volumes
    assert few == fading[:2]


def test_the_notes_that_the_game_changes_the_volume_of_do_not_slide_by_themselves(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """AddmusicK can only do one at a time."""
    play(monkeypatch, lambda time, note: np.interp(time, (0, 1.4), (0.1, 1)))
    fading = replace(NOTE, start=3 * RATE, end=5 * RATE, pitches=((3 * RATE, 440.0),), volumes=((0, 0), (RATE, 8)))
    instruments, played = record_song(Song(6.0, {0: [NOTE, fading]}, ()), gain=1.0).instruments()
    assert [bool(instruments[number].slides) for _, number in played[0]] == [True, False]


def test_a_note_that_slides_further_than_addmusick_can_is_several() -> None:
    pitches = tuple((round(step * RATE / 10), frequency(110 - 10 * step)) for step in range(9))
    voices = split_changes({0: [replace(NOTE, pitches=pitches)]})
    assert [round(midi(hz)) for note in voices[0] for _, hz in note.pitches] == [*range(110, 20, -10)]
    assert all(max(note.pitches[0][1], 0) <= note.pitches[-1][1] * 2 ** (REACH / 12) for note in voices[0])
    assert [note.end for note in voices[0]] == [voices[0][1].start, NOTE.end]


def test_notes_that_slide_far_in_other_directions_have_their_own_instruments() -> None:
    up, down = (replace(NOTE, start=start, pitches=((start, frequency(60)), (start + 100, frequency(to))))
                for start, to in ((0, 100), (1, 28)))
    assert pitch_ranges([up, down], [60], 0.0) == {down: 0, up: 1}
    assert pitch_ranges([up, replace(down, pitches=up.pitches)], [60], 0.0) == dict.fromkeys(
        [up, replace(down, pitches=up.pitches)], 0)


def test_the_notes_that_can_be_furthest_off_are_long_for_their_pitch() -> None:
    lengths = {60: 1, 62: 3, 64: 2, 65: 5, 67: 2}  # frames, by key
    notes = [replace(NOTE, start=0, end=frames * 735, pitches=((0, 440 * 2 ** ((key - 69) / 12)),))
             for key, frames in lengths.items()]
    assert [note.end // 735 for note in listen._longer_and_longer(notes)] == [1, 3, 5]
    assert [note.end // 735 for note in listen._longer_and_longer(notes[::-1])] == [2, 5]


def test_a_slow_attack_that_starts_too_soon_after_another_note_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def render(note: Note, held: float, seconds: float) -> np.ndarray:
        time = np.arange(round(seconds * SNES_RATE)) / SNES_RATE
        attack = 1 if note.before and note.before.released < 0.1 else np.minimum(time / 0.2, 1)
        return np.sin(2 * np.pi * note.hz * time) * attack * (time < held)

    monkeypatch.setattr(carried, "render_note", render)
    slow = replace(PATCH, operators=((0, 0, 10, 0, 0, 0, 0),) * 4)
    notes = [replace(NOTE, patch=slow, start=round(start * RATE), end=round((start + 0.5) * RATE))
             for start in (0, 0.5, 1, 1.5, 3)]
    assert [bool(note.before) for note in carried.carry_over({0: notes})[0]] == [False, True, True, True, False]
    after_another = carried.carry_over({0: [NOTE, moved(notes[0], NOTE.end)]})[0][1]
    assert after_another.before.patch == NOTE.patch


def test_a_short_note_that_goes_on_from_the_silent_end_of_another_one_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    def render(note: Note, held: float, seconds: float) -> np.ndarray:
        """It's silent after a short note."""
        time = np.arange(round(seconds * SNES_RATE)) / SNES_RATE
        return np.sin(2 * np.pi * note.hz * time) * (0.1 if note.before and note.before.held < 0.1 else 1)

    monkeypatch.setattr(carried, "render_note", render)
    carried._heard.cache_clear()
    slow = replace(PATCH, operators=((0, 0, 10, 0, 0, 0, 0),) * 4)
    notes = [replace(NOTE, patch=slow, start=round(start * RATE), end=round(end * RATE))
             for start, end in ((0, 0.15), (0.15, 0.2), (0.2, 0.35), (0.35, 0.4), (0.4, 1.4))]
    assert carried.without_silent_notes({0: notes}) == {0: [*notes[:2], *notes[3:]]}


def crawling(note: Note, held: float, seconds: float) -> np.ndarray:
    """An overtone gets loud for three seconds after the first key is pressed."""
    time = np.arange(round(seconds * SNES_RATE)) / SNES_RATE
    pressed = time + note.since / RATE + (note.before.held if note.before else 0)
    overtone = np.sin(2 * np.pi * 3 * note.hz * time) * np.minimum(pressed / 3, 1) ** 2
    return 0.1 * (np.sin(2 * np.pi * note.hz * time) + overtone) * (time < held)


CRAWLS = replace(PATCH, operators=((0, 0, 3, 0, 0, 0, 0),) * 4)


def test_what_was_before_a_note_that_gets_loud_very_slowly_knows_what_was_before_that() -> None:
    notes = [replace(NOTE, patch=CRAWLS, start=start * RATE, end=end * RATE) for start, end in ((0, 10), (10, 15), (15, 20))]
    pairs = dict(zip(notes[1:], notes))
    assert carried._before(notes[1], pairs) == Before(10.24, 0)
    assert carried._before(notes[2], pairs) == Before(5.12, 0, earlier=Before(10.24, 0))
    other = replace(notes[1], patch=replace(CRAWLS, algorithm=7))
    assert carried._before(notes[2], {notes[2]: other, other: notes[0]}) == Before(
        5.12, 0, other.patch, earlier=Before(10.24, 0, CRAWLS))


def test_what_was_before_a_note_that_gets_loud_very_slowly_counts_for_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(carried, "render_note", crawling)
    carried._heard.cache_clear()
    notes = [replace(NOTE, patch=CRAWLS, start=start * RATE, end=start * RATE + 3 * RATE) for start in range(0, 12, 3)]
    first, *later = carried.carry_over({0: notes})[0]
    assert first.before is None and all(note.before.held == 2.56 for note in later)


def test_a_note_that_only_fades_sooner_after_another_one_knows_what_was_before_it(monkeypatch: pytest.MonkeyPatch) -> None:
    def fading(note: Note, held: float, seconds: float) -> np.ndarray:
        time = np.arange(round(seconds * SNES_RATE)) / SNES_RATE
        return np.sin(2 * np.pi * note.hz * time) * np.where(time < (1 if note.before else 1.5), 1, 0.5) * (time < held)

    monkeypatch.setattr(carried, "render_note", fading)
    carried._heard.cache_clear()
    notes = [replace(NOTE, patch=CRAWLS, start=start * RATE, end=start * RATE + 3 * RATE) for start in (0, 3)]
    assert [bool(note.before) for note in carried.carry_over({0: notes})[0]] == [False, True]


def test_a_later_part_of_a_note_that_gets_loud_very_slowly_goes_on_from_there(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (record, listen, changing):
        monkeypatch.setattr(module, "render_note", crawling)
    listen.game_levels.cache_clear()
    changing._held.cache_clear()
    pitches = (0, frequency(96)), (round(1.52 * RATE), frequency(24))  # too far for one note
    first, second = split_changes({0: [replace(NOTE, patch=CRAWLS, pitches=pitches)]})[0]
    assert first.since == 0 and second.since / RATE == pytest.approx(1.52, abs=0.05)


def test_an_envelope_that_repeats_is_several_notes(monkeypatch: pytest.MonkeyPatch) -> None:
    play(monkeypatch, lambda time, note: np.where(time % 0.5 < 0.25, 1, 0) * np.where(time < 0.5, 1, 0.5))
    repeating = replace(NOTE, patch=replace(PATCH, operators=((0,) * 6 + (10,),) * 4))
    strikes = split_strikes({0: [repeating]})[0]
    assert [round(strike.start / RATE, 1) for strike in strikes] == [0, 0.5, 1, 1.5]
    assert [strike.attenuation for strike in strikes] == [0, 8, 8, 8]  # half as loud, in steps of 0.75 dB


def test_later_strikes_that_sound_different_from_the_first_share_a_recording(monkeypatch: pytest.MonkeyPatch) -> None:
    def volume(time: np.ndarray, note: Note) -> np.ndarray:
        pressed = time + note.since / RATE
        fades = np.where(pressed < 0.5, 0, 50)  # dB per second
        return np.where(pressed % 0.5 < 0.25, 10 ** (-(pressed % 0.5) * fades / 20), 0)

    play(monkeypatch, volume)
    first, *others = split_strikes({0: [replace(NOTE, patch=replace(PATCH, operators=((0,) * 6 + (10,),) * 4))]})[0]
    assert not first.since and len(others) == 3
    assert {round(strike.since / RATE, 1) for strike in others} == {0.5} and len({strike.since for strike in others}) == 1


def test_strikes_after_the_end_of_the_loop_come_at_its_start_once(monkeypatch: pytest.MonkeyPatch) -> None:
    play(monkeypatch, lambda time, note: np.where(time % 0.5 < 0.25, 1, 0))
    repeating = replace(NOTE, patch=replace(PATCH, operators=((0,) * 6 + (10,),) * 4))
    last = moved(repeating, 3 * RATE)  # until a second after the end
    for loop, voices in (0.0, {0: [last]}), (1.0, {0: [repeating, last]}):  # with and without an intro
        song = Song(4.0, voices, (), loop)
        strikes = [strike.start / RATE - loop for strike in record_song(song, gain=1.0).voices[0]]
        assert [round(start, 1) for start in strikes if 0 <= start < 1] == [0, 0.5]
        assert max(strikes) < 4 - loop


def test_an_envelope_that_stays_loud_after_its_first_strike_goes_on(monkeypatch: pytest.MonkeyPatch) -> None:
    def volume(time: np.ndarray, note: Note) -> np.ndarray:
        pressed = time + note.since / RATE
        return np.where(pressed < 0.4, 10 ** (-pressed * 5), 1)

    play(monkeypatch, volume)
    first, after = split_strikes({0: [replace(NOTE, patch=replace(PATCH, operators=((0,) * 6 + (11,),) * 4))]})[0]
    assert not first.since and after.since / RATE == pytest.approx(0.4, abs=0.1)


def test_an_envelope_that_restarts_the_wave_makes_the_pitch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every key plays the same pitch then, with another tone."""
    def buzz(note: Note, held: float, seconds: float) -> np.ndarray:
        time = np.arange(round(seconds * SNES_RATE)) / SNES_RATE
        return 0.1 * np.sin(2 * np.pi * note.hz * (time % (1 / 610))) * (time < held)

    for module in (record, listen):
        monkeypatch.setattr(module, "render_note", buzz)
    listen.game_levels.cache_clear()
    patch = replace(PATCH, operators=((0,) * 6 + (8,),) * 4)
    notes = [replace(NOTE, patch=patch, start=start, end=start + 2 * RATE, pitches=((start, hz),))
             for start, hz in ((0, 440.0), (3 * RATE, 550.0))]
    assert record.buzzes(notes) and not record.buzzes([NOTE])
    recorded = record_song(Song(6.0, {0: notes}, ()), gain=1.0)
    assert not any(recording.patch for recording in recorded.recordings)  # neither can use the other one's sample
    instruments, _ = recorded.instruments()
    assert len(instruments) == 2
    for instrument in instruments:
        loop = len(instrument.sample.samples) - instrument.sample.loop
        turns = loop / instrument.sample.rate * 610
        assert turns == pytest.approx(round(turns), abs=0.02)


def test_a_tremolo_that_a_loop_would_lose_is_played_by_addmusick(monkeypatch: pytest.MonkeyPatch) -> None:
    play(monkeypatch, lambda time, note: 1 - 0.25 * (1 - np.cos(2 * np.pi * LFO_SPEEDS[0] * time)) * bool(note.patch.tremolo))
    [group] = split([[replace(NOTE, lfo=8, patch=replace(PATCH, tremolo=2))]], tuning=0.0, gain=1.0, top=9600)
    assert group.instrument.tremolo.hz == LFO_SPEEDS[0]
    assert (1 - group.instrument.tremolo.depth / 256) ** 2 == pytest.approx(0.5, abs=0.1)


# The game does this: its sounds ring until they are 24 dB softer (measured: the bass of Rodeo Jim after 0.13 to 0.27 s, a
# voice of Psycrow after 0.92 s). The converter still records until 12 dB, and each try at 24 made other notes worse.
RINGS = "the ring is recorded until 12 dB softer, not 24 as in the game"


def ringing(note: Note, held: float, seconds: float) -> np.ndarray:
    """In Bubba 'n' Stix, many sounds go silent at once while they're held, but fade slowly once they're let go."""
    time = np.arange(round(seconds * SNES_RATE)) / SNES_RATE
    is_on = (time < 0.2) | (held < 0.2)
    return 0.1 * np.sin(2 * np.pi * note.hz * time) * 10 ** (-time / 2) * is_on


@pytest.mark.xfail(strict=True, reason=RINGS)
def test_a_sound_that_rings_for_long_is_recorded_with_its_ring(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(record, "render_note", ringing)
    alone, before_others = (record.fm_instrument([replace(NOTE, end=RATE // 10, cut=cut)], tuning=0.0, gain=1.0,
                                                 top=9600) for cut in (math.inf, 0.4 * RATE))
    assert alone.ring == pytest.approx(2.0)  # the longest there is, because you still hear it then
    assert alone.lasts(69) > 0.1 + alone.ring
    assert before_others.ring == pytest.approx(0.3)  # the next note cuts it off
    assert before_others.lasts(69) >= 0.4


@pytest.mark.xfail(strict=True, reason=RINGS)
@pytest.mark.parametrize("decibels_per_second, seconds", [(15, 1.6), (20, 1.2), (40, 0.6), (60, 0.4)])
def test_a_sound_rings_until_it_is_24_decibels_softer(monkeypatch: pytest.MonkeyPatch, decibels_per_second: int,
                                                      seconds: float) -> None:
    def fading(note: Note, held: float, length: float) -> np.ndarray:
        time = np.arange(round(length * SNES_RATE)) / SNES_RATE
        return 0.1 * np.sin(2 * np.pi * note.hz * time) * 10 ** (-decibels_per_second * time / 20)

    monkeypatch.setattr(record, "render_note", fading)
    instrument = record.fm_instrument([replace(NOTE, end=RATE // 10, cut=math.inf)], tuning=0.0, gain=1.0, top=9600)
    assert instrument.ring == pytest.approx(seconds, abs=0.05)


@pytest.mark.xfail(strict=True, reason=RINGS)
def test_a_sound_that_rings_longer_than_it_is_held_is_recorded_with_its_ring(monkeypatch: pytest.MonkeyPatch) -> None:
    def fades_once_let_go(note: Note, held: float, seconds: float) -> np.ndarray:
        time = np.arange(round(seconds * SNES_RATE)) / SNES_RATE
        return 0.1 * np.sin(2 * np.pi * note.hz * time) * 10 ** (-100 * np.maximum(time - held, 0) / 20)

    listen.game_levels.cache_clear()
    monkeypatch.setattr(record, "render_note", fades_once_let_go)
    monkeypatch.setattr(listen, "render_note", fades_once_let_go)
    note = replace(NOTE, end=RATE // 20, cut=math.inf)
    instrument = record.fm_instrument([note], tuning=0.0, gain=1.0, top=9600)
    heard = listen.our_levels(instrument, listen.alone(note), 0.0)
    assert heard[round(0.15 / STEP)] - heard[round(0.03 / STEP)] == pytest.approx(-10, abs=1.5)


def test_only_notes_that_are_clearly_louder_than_the_others_need_their_own_volume(monkeypatch: pytest.MonkeyPatch) -> None:
    """The game can let go of a short note before it's loud. A bit less loud isn't noticed."""
    in_game = {RATE: 0.0, RATE // 2: -1.0, RATE // 50: -6.0}
    monkeypatch.setattr(listen, "our_levels", lambda instrument, note, tuning: np.zeros(20))
    monkeypatch.setattr(listen, "game_levels", lambda note: np.full(20, in_game[note.end]))
    listen.louder_than_game.cache_clear()
    long, softer, short = (replace(NOTE, end=length, cut=2 * RATE) for length in in_game)
    instrument = Instrument(Sample(b"", 32000, 200, 0), 0x0400, 0)
    played = {0: [(long, 0), (moved(long, 3 * RATE), 0), (softer, 0), (short, 0)]}
    [((number, note), louder)] = find_louder(played, [instrument], tuning=0.0).items()
    assert (number, note.end) == (0, RATE // 50)
    assert louder == pytest.approx(6, abs=0.6)  # than what is usual, which is between the first two


def test_a_short_note_has_vibrato_while_it_rings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(record, "render_note", ringing)
    vibrato = replace(PATCH, vibrato=3)
    short = replace(NOTE, end=RATE // 10, lfo=8 | 2, patch=vibrato)
    alone, cut_off = (record.fm_instrument([replace(short, cut=cut)], tuning=0.0, gain=1.0, top=9600)
                      for cut in (math.inf, 0.2 * RATE))
    assert alone.vibrato and not cut_off.vibrato


def test_notes_that_are_let_go_early_have_their_own_instrument(monkeypatch: pytest.MonkeyPatch) -> None:
    """It keeps fading after them. The other one is over where the game's sound is."""
    monkeypatch.setattr(record, "render_note", ringing)
    monkeypatch.setattr(listen, "render_note", ringing)
    short, long = (replace(NOTE, end=round(seconds * RATE), cut=2 * RATE) for seconds in (0.1, 1.0))
    early, late = (group.instrument for group in split([[short, long]], tuning=0.0, gain=1.0, top=9600))
    assert early.silent_from(short) > RATE
    assert late.lasts(69) == pytest.approx(0.2, abs=0.02)


def test_a_loop_fades_at_another_speed_once_it_is_let_go(monkeypatch: pytest.MonkeyPatch) -> None:
    def fading(note: Note, held: float, seconds: float) -> np.ndarray:
        time = np.arange(round(seconds * SNES_RATE)) / SNES_RATE
        return 0.1 * np.sin(2 * np.pi * note.hz * time) * 10 ** (-np.maximum(time - held, 0))

    monkeypatch.setattr(record, "render_note", fading)
    looping = record.looped_fm_instrument([replace(NOTE, cut=3 * RATE)], tuning=0.0, gain=1.0, top=9600)
    assert looping.sample.sustain_rate == 0
    assert decibels_per_second(looping.release) == pytest.approx(-20, rel=0.2)


def test_a_note_that_fades_as_fast_when_it_is_let_go_is_held_while_it_rings(monkeypatch: pytest.MonkeyPatch) -> None:
    def fading(note: Note, held: float, seconds: float) -> np.ndarray:
        time = np.arange(round(seconds * SNES_RATE)) / SNES_RATE
        return 0.1 * np.sin(2 * np.pi * note.hz * time) * 10 ** (decibels_per_second(14) * time / 20)

    listen.game_levels.cache_clear()
    monkeypatch.setattr(record, "render_note", fading)
    monkeypatch.setattr(listen, "render_note", fading)
    ringing = replace(NOTE, cut=3 * RATE)
    maker = partial(record.looped_fm_instrument, envelope=Envelope(sustain_rate=14))
    assert maker([ringing], tuning=0.0, gain=1.0, top=9600).release == 14
    held = as_loud(maker, [ringing], tuning=0.0, gain=1.0, top=9600)
    assert held.release is None and held.let_go(ringing) > ringing.end


def test_a_loop_of_a_very_low_note_starts_late_enough_to_crossfade() -> None:
    low = replace(NOTE, pitches=((0, 14.0),))
    assert record.fm_instrument([low], tuning=0.0, gain=1.0, top=9600).lasts(9) == math.inf


def test_a_sound_whose_operators_have_their_own_pitches_has_no_loop() -> None:
    """It never repeats."""
    own_pitches = replace(NOTE, operator_pitches=((4, 500.0), (4, 600.0), (4, 700.0)))
    lasting = [record.fm_instrument([note], tuning=0.0, gain=1.0, top=9600).lasts(69)
               for note in (NOTE, own_pitches)]
    assert lasting == [math.inf, pytest.approx(2, abs=0.35)]  # as long as the note and what is recorded after it


def test_samples_that_dont_fit_lose_highs_or_give_way_to_another() -> None:
    recordings = []
    for note in NOTE, replace(NOTE, pitches=((0, 220.0),)):
        make = partial(record.fm_instrument, [note], 0.0, 1.0)
        recordings.append(Recording([note], make(9600), make, note.patch))
    sizes = [len(recording.instrument.sample.data) for recording in recordings]
    assert fit(recordings, sum(sizes), tuning=0.0, gain=1.0) == recordings
    [shared] = fit(recordings, max(sizes), tuning=0.0, gain=1.0)
    assert len(shared.borrowers) == 1
    with pytest.raises(ValueError, match="don't fit"):
        fit(recordings, 9, tuning=0.0, gain=1.0)


def test_a_hit_whose_waves_all_peak_at_once_can_be_as_loud_as_with_other_phases() -> None:
    def times_too_loud(wave: np.ndarray) -> float:
        with pytest.raises(TooLoudError) as error:
            whole(wave, seconds=0.2, gain=100, top=9600)
        return error.value.times

    time = np.arange(SNES_RATE // 5) / SNES_RATE - 0.05
    cosines, sines = (sum(wave(2 * np.pi * hz * time) for hz in range(500, 4000, 100)) * np.exp(-100 * abs(time))
                      for wave in (np.cos, np.sin))
    times = times_too_loud(cosines)
    assert times == pytest.approx(times_too_loud(sines), rel=0.02)
    soft, loud = (whole(cosines, seconds=0.2, gain=gain / times, top=9600) for gain in (1, 99))
    assert loud.power == pytest.approx(99 ** 2 * soft.power, rel=0.02)


def test_a_sample_that_would_be_too_loud_without_some_highs_loses_more_of_them() -> None:
    usual = partial(record.fm_instrument, [NOTE], 0.0, 1.0)

    def make(top: float) -> Instrument:
        if top == 9000:
            raise TooLoudError(1.1)
        sample = usual(9600).sample
        return replace(usual(9600), sample=replace(sample, data=Brr(sample.samples[16 * (top < 9600):])))

    size = len(make(9600).sample.data)
    [duller] = fit([Recording([NOTE], make(9600), make)], size - 1, tuning=0.0, gain=1.0)
    assert duller.top == 8400


def test_recordings_with_the_same_sample_only_take_up_room_once() -> None:
    make = partial(record.fm_instrument, [NOTE], 0.0, 1.0)
    recordings = [Recording([replace(NOTE, start=start)], make(9600), make) for start in (0, 1)]
    assert fit(recordings, len(make(9600).sample.data), tuning=0.0, gain=1.0) == recordings


def test_a_recording_that_becomes_the_one_it_was_split_from_joins_it() -> None:
    make = partial(record.fm_instrument, [NOTE], 0.0, 1.0)
    usual = make(9600)
    longer = replace(usual, sample=replace(usual.sample, data=Brr(np.tile(usual.sample.samples, 2))))
    split = replace(NOTE, start=1)
    recordings = [Recording([NOTE], usual, make),
                  Recording([split], longer, lambda top: longer, smaller=Recording([split], usual, make))]
    [joined] = fit(recordings, len(usual.sample.data), tuning=0.0, gain=1.0)
    assert joined.sounds == [NOTE, split] and joined.instrument == usual


def test_a_sound_that_fades_away_gets_a_loop_if_it_doesnt_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    play(monkeypatch, lambda time, note: 10 ** (-40 * time / 20))
    make = partial(record.fm_instrument, [NOTE], 0.0, 1.0)
    whole = Recording([NOTE], make(9600), make, NOTE.patch)
    size = len(whole.instrument.sample.data)
    [looped_one] = fit([whole], size // 5, tuning=0.0, gain=1.0)
    assert whole.instrument.sample.loop is None and looped_one.instrument.sample.loop is not None
    assert listen.furthest_off(looped_one.instrument, [NOTE], 0.0, 1.0) < 0.65


def test_later_parts_of_an_envelope_share_a_sample_if_they_dont_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    play(monkeypatch, lambda time, note: 1)
    parts = [replace(NOTE, start=start, end=start + RATE, pitches=((start, hz),), since=round(since * RATE))
             for start, hz, since in ((0, 440.0, 1.28), (RATE, 440.0, 2.56))]
    recorded = record_song(Song(2.0, {0: parts}, ()), gain=1.0)
    first, second = (len(recording.instrument.sample.data) for recording in recorded.recordings)
    instruments, _ = recorded.instruments(room=max(first, second))
    assert len({instrument.sample.data for instrument in instruments}) == 1


def test_notes_that_only_differ_in_volume_share_a_sample() -> None:
    notes = [Note(0, start, start + RATE, ((start, 440.0),), 4, PATCH, attenuation, 0)
             for start, attenuation in ((0, 8), (RATE, 0), (2 * RATE, 8))]
    [soft, loud], played = record_song(Song(3.0, {0: notes}, ()), gain=1.0).instruments()
    assert soft.sample.data == loud.sample.data
    assert 20 * math.log10((loud.volume / soft.volume) ** 2) == pytest.approx(6, abs=0.3)  # AddmusicK squares v
    assert [number for _, number in played[0]] == [0, 1, 0]


def test_long_notes_far_apart_have_a_loop() -> None:
    """If they don't fade out. These are held for longer than an instrument is recorded."""
    a6 = fm(0xA4, 0x34) + fm(0xA0, 0x3B)
    notes = b"".join(pitch + KEY_ON + wait(1.45) + KEY_OFF + wait(0.05) for pitch in (A4, a6, A4, a6))
    song = read_song(vgm.read(vgm_file(SPEAKERS_ON + notes, loop=0)))
    instruments, _ = record_song(song, gain=1.0).instruments()
    assert all(instrument.audible_samples == math.inf for instrument in instruments)
