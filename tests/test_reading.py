import random

import pytest
from build_vgm import A4, A5, DRUMS_ON, KEY_OFF, KEY_ON, SPEAKERS_ON, drum_hit, drum_samples, fm, vgm_file, wait

from gen2smw.reading import drums, fm_notes, vgm
from gen2smw.reading.song import read_song
from gen2smw.reading.vgm import Command, Log


@pytest.mark.parametrize(("file", "reason"), [
    (b"RIFF", "not a VGM file"),
    (vgm_file(b"", clock=7600489), "only NTSC"),
    (vgm_file(b"\x50\x90"), "square-wave"),
])
def test_a_file_that_cannot_be_ported_is_refused(file: bytes, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        vgm.read(file)


def test_a_log_is_written_as_it_was_read() -> None:
    commands = (Command(0, 0, 0x30, 1), Command(10, 1, 0x30, 2), Command(100_000, 0, 0x28, 0xF0))
    log = Log(commands, length=200_000)
    assert vgm.read(vgm.write(log)) == log


def test_a_note_has_its_length_and_pitches() -> None:
    log = vgm.read(vgm_file(SPEAKERS_ON + A4 + KEY_ON + wait(1) + A5 + wait(1) + KEY_OFF))
    [note] = fm_notes.read(log)
    assert (note.voice, note.start, note.end) == (0, 0, 2 * vgm.RATE)
    assert [(time, round(fm_notes.midi(hz))) for time, hz in note.pitches] == [(0, 69), (vgm.RATE, 81)]


def test_a_drum_that_is_cut_short_is_still_the_same_drum() -> None:
    drum = random.Random(1).randbytes(300)
    commands = drum_samples(drum) + DRUMS_ON + drum_hit(300) + wait(0.5) + drum_hit(200) + wait(0.5)
    found = drums.read(vgm.read(vgm_file(commands)))
    assert [hit.drum for hit in found.hits] == [0, 0]
    assert found.samples == (drum,)
    assert found.rate == pytest.approx(vgm.RATE / 5)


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


def quarter_notes(count: int) -> bytes:
    return b"".join((A4 if number % 2 else A5) + KEY_ON + wait(0.25) + KEY_OFF + wait(0.25) for number in range(count))


def test_a_song_is_cut_to_one_loop() -> None:
    song = read_song(vgm.read(vgm_file(SPEAKERS_ON + quarter_notes(8), loop=0)))
    assert song.seconds == pytest.approx(4)
    assert {voice: len(notes) for voice, notes in song.voices.items()} == {0: 8}


def test_a_song_with_an_intro_is_refused() -> None:
    intro = SPEAKERS_ON + fm(0xB0, 7) + quarter_notes(3) + fm(0xB0, 0)
    log = vgm.read(vgm_file(intro + quarter_notes(8), loop=len(intro)))
    with pytest.raises(ValueError, match="intros aren't supported"):
        read_song(log)
