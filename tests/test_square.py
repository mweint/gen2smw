from collections.abc import Sequence

import numpy as np
import pytest
from build_vgm import vgm_file

from gen2smw.instruments.envelope import fit, split
from gen2smw.instruments.square import square_instruments, square_kinds
from gen2smw.reading import vgm
from gen2smw.reading.fm_notes import Note, midi
from gen2smw.reading.game_vibrato import with_vibrato
from gen2smw.reading.sn76489 import CLOCK, VOLUMES, Waveform
from gen2smw.reading.square_notes import read
from gen2smw.reading.vgm import FRAME

TONE_1, TONE_3, NOISE = 0, 2, 3
C5, D5 = 214, 190  # periods
RANDOM_AS_FAST_AS_TONE_3 = 7


def write(*values: int) -> bytes:
    return b"".join(bytes((0x50, value)) for value in values)


def pitch(voice: int, period: int) -> bytes:
    return write(0x80 | voice << 5 | period & 15, period >> 4)


def noise(kind: int) -> bytes:
    return write(0x80 | NOISE << 5 | kind)


def volume(voice: int, *steps: int) -> bytes:
    """A volume for each frame, in steps below full."""
    return b"".join(write(0x90 | voice << 5 | step) + b"\x62" for step in steps)


def notes(commands: bytes) -> list[Note]:
    return read(vgm.read(vgm_file(commands)))


def test_a_note_has_its_length_and_pitch() -> None:
    [note] = notes(pitch(TONE_1, C5) + volume(TONE_1, 2, 2, 2, 2, 15))
    assert (note.start, note.end, note.attenuation) == (0, 4 * FRAME, 2)
    assert note.hz == CLOCK / 32 / C5
    assert (note.patch.waveform, note.patch.shape) == (Waveform.SQUARE, ((0, 0),))


def test_a_volume_that_goes_down_and_jumps_up_makes_notes_of_one_instrument() -> None:
    commands = pitch(TONE_1, C5) + volume(TONE_1, 0, 2, 4, 6, 6, 6) + pitch(TONE_1, D5) + volume(TONE_1, 0, 2, 4, 15)
    first, second = notes(commands)
    assert [round(midi(note.hz)) for note in (first, second)] == [72, 74]
    assert (first.start, first.end, second.start, second.end) == (0, 6 * FRAME, 6 * FRAME, 9 * FRAME)
    assert first.patch == second.patch
    assert first.patch.shape == ((0, 0), (FRAME, 2), (2 * FRAME, 4), (3 * FRAME, 6))


def test_a_note_whose_loud_start_is_over_much_sooner_is_another_instrument() -> None:
    def hit(loud: int) -> bytes:
        """A loud start that lasts some time steps, and then five frames that are 8 dB softer."""
        return write(0x90 | TONE_1 << 5 | 7) + b"\x61" + loud.to_bytes(2, "little") + volume(TONE_1, *[11] * 5)

    *usual, short = notes(pitch(TONE_1, C5) + b"".join(map(hit, [FRAME] * 5 + [FRAME // 4])) + volume(TONE_1, 15))
    assert len({note.patch for note in usual}) == 1
    assert short.patch != usual[0].patch
    assert short.patch.shape[1][0] == FRAME // 4


def test_a_pitch_that_moves_a_little_on_every_frame_is_a_bend() -> None:
    slide = b"".join(pitch(TONE_1, C5 - 6 * frame) + volume(TONE_1, 0) for frame in range(5))
    [note] = notes(slide + volume(TONE_1, 15))
    assert len(note.pitches) == 5


def test_a_pitch_that_jumps_at_a_flat_volume_is_a_new_note() -> None:
    held = volume(TONE_1, *[0] * 8)
    assert len(notes(pitch(TONE_1, C5) + held + pitch(TONE_1, D5) + held)) == 2


def test_noise_can_follow_the_third_square_wave() -> None:
    commands = noise(RANDOM_AS_FAST_AS_TONE_3) + pitch(TONE_3, 100) + volume(NOISE, 0, 0, 0, 15)
    [note] = notes(commands)
    assert (note.patch.waveform, note.hz) == (Waveform.NOISE, CLOCK / 32 / 100 / 16)


def test_a_sample_that_a_note_plays_with_its_volume_is_refused() -> None:
    sample = b"".join(write(0x90 | step) + b"\x74" for step in [0, 8] * 50)
    with pytest.raises(ValueError, match="with the volume of a note at 0.00 s"):
        notes(pitch(TONE_1, C5) + sample)


def test_the_writes_survive() -> None:
    def registers(log: vgm.Log) -> dict[tuple[int, int], int]:
        return {(command.time, command.register): command.value for command in log.commands}

    log = vgm.read(vgm_file(pitch(TONE_1, C5) + noise(4) + volume(TONE_1, 0, 3, 15)))
    assert registers(vgm.read(vgm.write(log))) == registers(log)


def test_a_flat_volume_needs_no_envelope() -> None:
    assert fit(((0, 0),), 30 * FRAME).envelope.registers == (0xFF, 0xE0)


def test_a_volume_that_one_envelope_cannot_follow_is_split() -> None:
    swell = (0, 6), (10 * FRAME, 0), (20 * FRAME, 6), (30 * FRAME, 0)
    end = 40 * FRAME
    assert not fit(swell, end)
    parts = split(swell, end)
    ends = [*(part.start for part in parts[1:]), end]
    assert len(parts) > 1
    assert all(fit(part.shape, until - part.start) for part, until in zip(parts, ends))


def test_a_pitch_that_goes_up_and_down_is_vibrato() -> None:
    wobble = [0] * 11 + [0, -2, -4, -2, 0, 2, 4, 2] * 4
    long = b"".join(pitch(TONE_1, C5 + change) + volume(TONE_1, 0) for change in wobble) + volume(TONE_1, 15)
    first, second = with_vibrato(notes(long + pitch(TONE_1, D5) + volume(TONE_1, *[0] * 10, 15)))
    [(start, vibrato)] = first.later_vibratos
    assert vibrato.hz == pytest.approx(60 / 8, rel=0.05)
    assert start == pytest.approx(11 * FRAME, abs=FRAME)
    assert 25 < vibrato.cents < 45
    assert len(first.pitches) == 1
    assert second.patch == first.patch


@pytest.mark.parametrize("steps", [[5] * 20, range(15)])
def test_instruments_that_share_a_sample_have_their_own_power(steps: Sequence[int]) -> None:
    sounds = notes(pitch(TONE_1, C5) + volume(TONE_1, *[0] * 20, 15, *steps, 15))
    kinds = square_kinds(sounds, 0.0)
    instruments = square_instruments({kinds[note]: [note] for note in sounds}, 0.0, 1.0, 16000)
    loud, soft = (instruments[kinds[note]].sample for note in sounds)
    assert loud.data == soft.data
    assert soft.power / loud.power == pytest.approx(np.mean([VOLUMES[step] ** 2 for step in steps]), rel=0.02)
