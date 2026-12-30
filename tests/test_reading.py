import random

import pytest
from build_vgm import A4, A5, DRUMS_ON, KEY_OFF, KEY_ON, SPEAKERS_ON, drum_hit, drum_samples, fm, vgm_file, wait

from gen2smw.instruments.tuning import HIT_PITCH, hit_pitch
from gen2smw.reading import drums, fm_notes, vgm, ym2612
from gen2smw.reading.song import read_song
from gen2smw.reading.vgm import Command, Log
from gen2smw.reading.ym2612 import Speakers


@pytest.mark.parametrize(("file", "reason"), [
    (b"RIFF", "not a VGM file"),
    (vgm_file(b"", clock=8053975), "isn't a Genesis's"),
    (vgm_file(b"\xb2\x00\x00"), "32X"),
])
def test_a_file_that_cannot_be_ported_is_refused(file: bytes, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        vgm.read(file)


def test_commands_for_other_chips_are_skipped() -> None:
    game_gear_stereo, arcade_chip = b"\x4f\xff", b"\x54\x66\x66"
    other_samples = b"\x67\x66\x80" + bytes((4, 0, 0, 0)) + b"\x66" * 4
    log = vgm.read(vgm_file(game_gear_stereo + arcade_chip + other_samples + wait(1)))
    assert (log.length, log.commands) == (vgm.RATE, ())


def test_a_log_is_written_as_it_was_read() -> None:
    commands = (Command(0, 0, 0x30, 1), Command(10, 1, 0x30, 2), Command(100_000, 0, 0x28, 0xF0))
    log = Log(commands, length=200_000)
    assert vgm.read(vgm.write(log)) == log


def test_a_note_has_its_length_and_pitches() -> None:
    log = vgm.read(vgm_file(SPEAKERS_ON + A4 + KEY_ON + wait(1) + A5 + wait(1) + KEY_OFF))
    [note] = fm_notes.read(log)
    assert (note.voice, note.start, note.end) == (0, 0, 2 * vgm.RATE)
    assert [(time, round(fm_notes.midi(hz))) for time, hz in note.pitches] == [(0, 69), (vgm.RATE, 81)]


def test_a_pal_console_plays_a_little_lower() -> None:
    ntsc, pal = (vgm.read(vgm_file(SPEAKERS_ON + A4 + KEY_ON + wait(1), clock)) for clock in (ym2612.CLOCK, 7600489))
    [in_tune], [lower] = fm_notes.read(ntsc), fm_notes.read(pal)
    assert fm_notes.midi(in_tune.hz) - fm_notes.midi(lower.hz) == pytest.approx(0.16, abs=0.01)
    assert vgm.read(vgm.write(pal)).speed == pal.speed


def test_a_note_knows_what_cuts_it_off() -> None:
    """The next one in its voice, or the end of the log."""
    log = vgm.read(vgm_file(SPEAKERS_ON + A4 + 2 * (KEY_ON + wait(1) + KEY_OFF + wait(1))))
    assert [note.cut / vgm.RATE for note in read_song(log).voices[0]] == [2, 4]


def test_a_note_can_be_in_one_speaker_or_none() -> None:
    commands = b"".join(fm(0xB4, panning) + KEY_ON + wait(1) + KEY_OFF for panning in (0x80, 0x40, 0))
    notes = fm_notes.read(vgm.read(vgm_file(commands)))
    assert [note.speakers for note in notes] == [Speakers.LEFT, Speakers.RIGHT]


def note_changed_before_its_end(steps: int) -> list[fm_notes.Note]:
    """A note whose instrument changes some steps before it's let go, which is when the next one starts."""
    commands = KEY_ON + wait(1) + fm(0x40, 9) + wait(steps / vgm.RATE) + KEY_OFF + KEY_ON + wait(1) + KEY_OFF
    return fm_notes.read(vgm.read(vgm_file(commands)))


def test_the_next_instrument_is_set_just_before_a_note_ends() -> None:
    first, second = note_changed_before_its_end(65)  # what Bubba 'n' Stix takes
    assert first.patch != second.patch


def test_an_instrument_can_change_during_a_note() -> None:
    first, second = note_changed_before_its_end(vgm.FRAME)
    [change] = first.changes
    assert (change.after, change.patch) == (vgm.RATE, second.patch)
    assert first.patch != second.patch and not second.changes


def held_note(*later: bytes) -> fm_notes.Note:
    """A note where something else is set every half a second."""
    commands = SPEAKERS_ON + LOUD + A4 + KEY_ON + b"".join(wait(0.5) + command for command in later)
    [note] = fm_notes.read(vgm.read(vgm_file(commands + wait(0.5) + KEY_OFF)))
    return note


HALF = vgm.RATE // 2
LOUD = fm(0xB0, 7) + b"".join(fm(0x40 + operator, 10) for operator in (0, 4, 8, 12))  # you hear all four
SOFTER, SOFTEST = (b"".join(fm(0x40 + operator, level) for operator in (0, 4, 8, 12)) for level in (20, 30))


def test_operators_that_all_get_softer_change_the_volume_and_not_the_instrument() -> None:
    note = held_note(SOFTER, SOFTEST)
    assert note.volumes == ((0, 0), (HALF, 10), (2 * HALF, 20))
    assert (note.attenuation, note.changes) == (10, ())


def test_a_note_can_go_to_another_speaker() -> None:
    note = held_note(fm(0xB4, 0x80), fm(0xB4, 0x40))
    assert note.sides == ((0, Speakers.BOTH), (HALF, Speakers.LEFT), (2 * HALF, Speakers.RIGHT))
    assert not note.changes


def test_a_note_ends_when_the_game_silences_it() -> None:
    silent = b"".join(fm(0x40 + operator, 127) for operator in (0, 4, 8, 12))
    assert held_note(silent, b"").end == HALF


def test_the_vibrato_of_the_chip_can_start_during_a_note() -> None:
    note = held_note(fm(0x22, 0x08), fm(0xB4, 0xC5))
    [(start, vibrato)] = note.later_vibratos
    assert (note.own_vibrato, start, vibrato.hz) == (None, 2 * HALF, ym2612.VIBRATO_SPEEDS[0])
    assert not note.changes


def test_a_vibrato_that_is_too_fast_for_addmusick_goes_on_as_it_was() -> None:
    commands = fm(0xB4, 0xC5) + fm(0x22, 0x0B) + KEY_ON + wait(1) + fm(0x22, 0x0F) + wait(1) + KEY_OFF
    [note] = fm_notes.read(vgm.read(vgm_file(commands)))
    assert (note.vibrato.hz, note.later_vibratos) == (ym2612.VIBRATO_SPEEDS[3], ())


def test_notes_of_an_instrument_share_a_vibrato_if_the_speed_is_nearly_the_same() -> None:
    commands = fm(0xB4, 0xC5) + b"".join(fm(0x22, lfo) + KEY_ON + wait(1) + KEY_OFF for lfo in (0x0C, 0x0B, 0x0B, 0x0D))
    notes = fm_notes.read(vgm.read(vgm_file(commands)))
    assert [note.lfo for note in notes] == [0x0B, 0x0B, 0x0B, 0x0D]


def test_a_part_of_a_note_starts_with_what_the_note_has_there() -> None:
    note = held_note(SOFTER + fm(0xB4, 0x80), SOFTEST)
    part = note.part(note.start + HALF, note.end, note.attenuation)
    assert (part.attenuation, part.speakers, part.sides) == (20, Speakers.LEFT, ())
    assert part.volumes == ((0, 0), (HALF, 10))


def test_what_the_chip_ignores_is_not_in_the_instrument() -> None:
    """Bubba 'n' Stix writes many such values for the envelopes that repeat. Those from 8 to 15 do something."""
    commands = b"".join(fm(0x90, value) + KEY_ON + wait(1) + KEY_OFF for value in (0, 192, 3, 11, 59))
    off, too_high, not_on, on, on_too = (note.patch for note in fm_notes.read(vgm.read(vgm_file(commands))))
    assert off == too_high == not_on != on == on_too


ALL_BUT_FIRST_ON = fm(0x28, 0xE0)


def test_an_operator_that_is_not_started_is_not_in_the_instrument() -> None:
    commands = b"".join(fm(0x30, first) + ALL_BUT_FIRST_ON + wait(1) + KEY_OFF for first in (5, 6))
    one, other = fm_notes.read(vgm.read(vgm_file(commands)))
    assert one.patch == other.patch
    assert one.patch.started == 0xE


def test_operators_can_start_during_a_note() -> None:
    [note] = fm_notes.read(vgm.read(vgm_file(ALL_BUT_FIRST_ON + wait(1) + KEY_ON + wait(1))))
    [change] = note.changes
    assert (note.patch.started, change.patch.started, change.struck) == (0xE, 0xF, 1)


def test_operators_of_voice_3_can_have_their_own_pitches() -> None:
    a4, a5, a6 = (0x24, 0x3B), (0x2C, 0x3B), (0x34, 0x3B)
    own_pitches = b"".join(fm(0xAC + place, high) + fm(0xA8 + place, low)
                           for place, (high, low) in ((1, a5), (2, a6), (0, a4)))  # operators 1, 2 and 3
    voice_pitch = fm(0xA6, a4[0]) + fm(0xA2, a4[1])
    commands = fm(0x27, 0x40) + own_pitches + voice_pitch + fm(0x28, 0xF2) + wait(1) + fm(0x28, 2)
    [note] = fm_notes.read(vgm.read(vgm_file(commands)))
    assert (round(fm_notes.midi(note.hz)), note.patch.apart) == (69, (12, 24, 0))


def test_operators_of_voice_3_can_play_several_notes() -> None:
    """Each starts and stops its own one."""
    a4, a5 = (0x24, 0x3B), (0x2C, 0x3B)
    pitches = b"".join(fm(0xAC + place, high) + fm(0xA8 + place, low) for place, (high, low) in ((1, a4), (0, a5)))
    commands = (fm(0x27, 0x40) + fm(0xB2, 7) + pitches + fm(0x28, 0x12) + wait(0.5) + fm(0x28, 0x32) + wait(0.5)
                + fm(0x28, 0x22) + wait(0.5) + fm(0x28, 0x02))
    notes = fm_notes.read(vgm.read(vgm_file(commands)))
    assert len({note.voice for note in notes}) == 2
    assert [(note.start // HALF, note.end // HALF) for note in notes] == [(0, 2), (1, 3)]


def test_a_timer_can_play_notes() -> None:
    """It starts all operators again so often that you hear a pitch."""
    every = 1024 - 121  # samples of the chip, which are 1 / 440 s
    timer = fm(0x24, every >> 2) + fm(0x25, every & 3)
    commands = timer + fm(0x27, 0x81) + wait(1) + fm(0x27, 0) + wait(1)
    [note] = fm_notes.read(vgm.read(vgm_file(commands)))
    assert (note.voice, note.start, note.end) == (2, 0, vgm.RATE)
    assert note.hz == pytest.approx(440, rel=0.01)
    assert note.patch.is_timed and len(note.operator_pitches) == 4


def test_a_drum_that_is_cut_short_is_still_the_same_drum() -> None:
    drum = random.Random(1).randbytes(300)
    commands = drum_samples(drum) + DRUMS_ON + drum_hit(300) + wait(0.5) + drum_hit(200) + wait(0.5)
    found = drums.read(vgm.read(vgm_file(commands)))
    assert [hit.drum for hit in found.hits] == [0, 0]
    [only] = found.drums
    assert only.samples == drum
    assert only.rate == pytest.approx(vgm.RATE / 5)


def test_a_drum_that_is_logged_in_two_pieces_is_one_hit() -> None:
    drum = random.Random(1).randbytes(300)
    pieces = drum_hit(150) + drum_hit(150, start=150)
    commands = drum_samples(drum) + DRUMS_ON + drum_hit(300) + wait(0.5) + pieces + wait(0.5)
    assert [hit.drum for hit in drums.read(vgm.read(vgm_file(commands))).hits] == [0, 0]


def test_drums_that_follow_each_other_right_away_are_two_hits() -> None:
    two_drums = random.Random(1).randbytes(600)
    first, second = drum_hit(300), drum_hit(300, start=300)
    commands = drum_samples(two_drums) + DRUMS_ON + first + wait(0.5) + second + wait(0.5) + drum_hit(600)
    assert [hit.drum for hit in drums.read(vgm.read(vgm_file(commands))).hits] == [0, 1, 0, 1]


def test_drums_are_in_the_speakers_of_voice_6() -> None:
    hit, only_right = drum_hit(300) + wait(0.5), b"\x53\xb6\x40"
    commands = drum_samples(random.Random(1).randbytes(300)) + DRUMS_ON + hit + only_right + hit
    found = drums.read(vgm.read(vgm_file(commands)))
    assert [hit.speakers for hit in found.hits] == [Speakers.BOTH, Speakers.RIGHT]


def test_a_drum_can_play_at_several_speeds() -> None:
    hits = b"".join(drum_hit(300, steps=steps) + wait(0.5) for steps in (4, 4, 8))
    found = drums.read(vgm.read(vgm_file(drum_samples(random.Random(1).randbytes(300)) + DRUMS_ON + hits)))
    assert [drum.rate for drum in found.drums] == [vgm.RATE / 4]
    assert [round(hit_pitch(hit.speed)) - HIT_PITCH for hit in found.hits] == [0, 0, -12]


def test_a_hit_that_the_file_stores_in_two_places_is_one() -> None:
    drum = random.Random(1).randbytes(300)
    pieces = drum_hit(150, start=300) + drum_hit(150, start=150)
    other_moment = wait(0.51)  # not on the same moment of a frame, unlike in ToeJam & Earl
    commands = drum_samples(drum + drum[:150]) + DRUMS_ON + pieces + other_moment + drum_hit(300)
    assert [hit.drum for hit in drums.read(vgm.read(vgm_file(commands))).hits] == [0, 0]


def test_a_single_sample_is_no_drum() -> None:
    """Games write one when they switch the drums on or off."""
    hit_and_edge = drum_samples(random.Random(1).randbytes(300)) + DRUMS_ON + drum_hit(300) + fm(0x2A, 0x90)
    assert len(drums.read(vgm.read(vgm_file(hit_and_edge + wait(1) + fm(0x2A, 0x90)))).hits) == 1


def quarter_notes(count: int) -> bytes:
    return b"".join((A4 if number % 2 else A5) + KEY_ON + wait(0.25) + KEY_OFF + wait(0.25) for number in range(count))


def test_a_song_is_cut_to_one_loop() -> None:
    song = read_song(vgm.read(vgm_file(SPEAKERS_ON + quarter_notes(8), loop=0)))
    assert song.seconds == pytest.approx(4)
    assert {voice: len(notes) for voice, notes in song.voices.items()} == {0: 8}


@pytest.mark.parametrize("intro", [
    SPEAKERS_ON + fm(0xB0, 7) + quarter_notes(3) + fm(0xB0, 0),  # another instrument
    fm(0xB4, 0x80) + quarter_notes(3) + SPEAKERS_ON,  # another speaker
])
def test_an_intro_is_kept_apart_from_the_loop(intro: bytes) -> None:
    song = read_song(vgm.read(vgm_file(intro + quarter_notes(8), loop=len(intro))))
    assert song.loop == pytest.approx(1.5, abs=0.25)  # anywhere between the last note of the intro and the first after
    assert song.seconds - song.loop == pytest.approx(4)
    assert len(song.voices[0]) == 3 + 8


def test_a_note_that_is_struck_again_and_again_ends_before_the_loop_starts() -> None:
    """The loop would strike it each time, but the game only plays it once."""
    other_voice = fm(0xB5, 0xC0) + fm(0xA5, 0x24) + fm(0xA1, 0x3B)
    held = b"".join(fm(0x90 + 4 * operator + 1, 0x08) for operator in range(4)) + fm(0x28, 0xF1)
    intro = SPEAKERS_ON + other_voice + quarter_notes(3) + held + quarter_notes(1)
    looped = quarter_notes(1) + fm(0x28, 0x01) + quarter_notes(7)  # the note ends in the first pass
    song = read_song(vgm.read(vgm_file(intro + looped, loop=len(intro))))
    [note] = song.voices[1]
    assert note.start / vgm.RATE == pytest.approx(1.5) and note.end / vgm.RATE == pytest.approx(2.5)
    assert song.loop > 2.5


def test_a_log_that_repeats_later_than_the_song_loops_to_the_start() -> None:
    """The game loops the song, but the logger only noticed two notes later."""
    noticed = SPEAKERS_ON + quarter_notes(2)
    song = read_song(vgm.read(vgm_file(noticed + quarter_notes(8), loop=len(noticed))))
    assert (song.loop, song.seconds) == (0, pytest.approx(4))
    assert len(song.voices[0]) == 8


def test_a_song_that_ends_is_kept_whole() -> None:
    song = read_song(vgm.read(vgm_file(SPEAKERS_ON + wait(1) + quarter_notes(8) + wait(1))))
    assert song.loop is None
    assert song.seconds == pytest.approx(3.75)
    assert [round(note.start / vgm.RATE, 2) for note in song.voices[0]] == [number / 2 for number in range(8)]


def test_a_note_on_the_loop_point_is_read_once() -> None:
    """Notes there can be logged just before it, and then again at the end, on another voice."""
    on_voice_2 = fm(0x28, 0xF1) + wait(0.001)
    voice_2 = fm(0xB5, 0xC0) + fm(0xA5, 0x24) + fm(0xA1, 0x3B)
    before = SPEAKERS_ON + voice_2 + quarter_notes(4) + on_voice_2
    looped = wait(0.249) + fm(0x28, 0x01) + wait(0.25) + quarter_notes(7) + A4 + KEY_ON + wait(0.001)
    song = read_song(vgm.read(vgm_file(before + looped, loop=len(before))))
    assert max(note.end - note.start for notes in song.voices.values() for note in notes) < 0.3 * vgm.RATE


def test_a_note_that_is_held_until_the_end_stops_where_the_loop_starts_one() -> None:
    """The log can lack the key off, and a key on for a note that is on doesn't do anything."""
    intro = SPEAKERS_ON + fm(0xB0, 7) + quarter_notes(3) + fm(0xB0, 0)
    looped = quarter_notes(7) + A4 + KEY_ON + wait(0.5)
    song = read_song(vgm.read(vgm_file(intro + looped, loop=len(intro))))
    assert len(song.voices[0]) == 3 + 8


def test_a_log_that_loops_just_after_the_song_did_has_the_first_note_once() -> None:
    """The game has already started it on another voice."""
    voice_2 = fm(0x28, 0x01) + fm(0xB5, 0xC0) + fm(0xA5, 0x2C) + fm(0xA1, 0x3B)
    first_again = fm(0x28, 0xF1) + wait(0.008)
    song = read_song(vgm.read(vgm_file(SPEAKERS_ON + voice_2 + quarter_notes(8) + first_again, loop=0)))
    assert {voice: len(notes) for voice, notes in song.voices.items()} == {0: 8}
