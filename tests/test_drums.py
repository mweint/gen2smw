"""Every way that a song can play drum samples."""

import math
import struct
from collections.abc import Callable, Iterable

import numpy as np
import pytest
from build_vgm import A4, DRUMS_ON, KEY_OFF, KEY_ON, SPEAKERS_ON, drum_samples, fm, vgm_file

from gen2smw.convert import make_port
from gen2smw.emulator import SNES_RATE, render_drum
from gen2smw.reading import drums, vgm
from gen2smw.reading.drums import Drums
from gen2smw.reading.packed import Tables
from gen2smw.reading.streams import REPEATS, LengthIn
from gen2smw.reading.vgm import RATE
from gen2smw.reading.ym2612 import DRUM_VOICE, Speakers

HZ = 8000
BEAT = 0.25  # seconds
PATTERN = [0, 2, 1, 2, 0, 0, 1, 2, 2, 0, 1, 0, 2, 1, 1, 0]  # a drum for each half beat, which cuts off the one before
FM_DRUMS = b"\x02\x00\x2a"  # what a stream plays: the chip, port and register
Events = Iterable[tuple[float, bytes]]  # commands and when they come, in seconds


def drum(seed: int, count: int) -> bytes:
    """A tone with noise that both fade out."""
    time = np.arange(count) / HZ
    wave = np.sin(2 * np.pi * (150 + 60 * seed) * time) + np.random.default_rng(seed).normal(0, 0.3, count)
    return bytes(np.clip(128 + 80 * wave * np.exp(-2 * np.arange(count) / count), 0, 255).astype(np.uint8))


DRUMS = [drum(1, 1600), drum(2, 990), drum(3, 2400)]


def timed(events: Events, seconds: float, start: bytes = b"") -> bytes:
    """A file with commands at some times, which loops as a whole."""
    commands, now = bytearray(start + DRUMS_ON + SPEAKERS_ON), 0
    for time, command in [*sorted(events, key=lambda event: event[0]), (seconds, b"")]:
        steps = math.ceil(round(time * RATE, 3)) - now
        commands += b"\x61" + struct.pack("<H", steps) + command
        now += steps
    return vgm_file(bytes(commands), loop=0)


def set_up(chip: bytes = FM_DRUMS, hz: int = HZ) -> bytes:
    """The drums as blocks of samples, and stream 0 to play them on a chip."""
    return b"".join(map(drum_samples, DRUMS)) + b"\x90\x00" + chip + b"\x91\x00\x00\x01\x00" + speed(hz)


def speed(hz: int) -> bytes:
    return b"\x92\x00" + struct.pack("<I", hz)


def start(place: int, mode: int, length: int) -> bytes:
    return b"\x93\x00" + struct.pack("<IBI", place, mode, length)


def start_block(number: int, flags: int = 0) -> bytes:
    return b"\x95\x00" + struct.pack("<HB", number, flags)


STOP = b"\x94\x00"


def streamed_blocks() -> bytes:
    return timed([(place * BEAT / 2, start_block(number)) for place, number in enumerate(PATTERN)], 8 * BEAT, set_up())


def streamed_from_places() -> bytes:
    """With a length in samples, and the next one keeps that."""
    events = []
    for place, number in enumerate(PATTERN):
        first = sum(map(len, DRUMS[:number]))
        is_same = place and PATTERN[place - 1] == number
        command = start(0xFFFFFFFF, LengthIn.LAST, 0) if is_same else start(first, LengthIn.SAMPLES, len(DRUMS[number]))
        events.append((place * BEAT / 2, command))
    return timed(events, 8 * BEAT, set_up())


def samples_until_next(skips_repeats: bool = False) -> bytes:
    """Every sample as a write to the chip. Some tools leave out those that are like the one before."""
    events, last = [], -1
    for place, number in enumerate(PATTERN):
        for sample, value in enumerate(DRUMS[number][:round(BEAT / 2 * HZ)]):
            if value != last or not skips_repeats:
                events.append((place * BEAT / 2 + sample / HZ, fm(0x2A, value)))
            last = value
    return timed(events, 8 * BEAT)


def read(file: bytes) -> Drums:
    return drums.read(vgm.read(file))


@pytest.mark.parametrize("file", [
    streamed_blocks(), streamed_from_places(), samples_until_next(), samples_until_next(skips_repeats=True)])
def test_the_same_drums_are_found_however_the_file_plays_them(file: bytes) -> None:
    found = read(file)
    assert [hit.start / RATE for hit in found.hits] == pytest.approx([place * BEAT / 2 for place in range(16)], abs=0.001)
    number = dict(zip(PATTERN, [hit.drum for hit in found.hits]))
    assert [number[drum] for drum in PATTERN] == [hit.drum for hit in found.hits]
    assert sorted(number.values()) == [0, 1, 2]
    assert [drum.rate for drum in found.drums] == pytest.approx([HZ] * 3, rel=0.001)
    for drum_number, own in number.items():
        heard = DRUMS[drum_number][:round(BEAT / 2 * HZ)]
        assert abs(len(found.drums[own].samples) - len(heard)) <= 10
        assert found.drums[own].samples[:900] in heard


def test_a_written_drum_is_found_after_itself_if_it_ends_with_the_value_it_starts_with() -> None:
    sounds = [bytes([100 + number]) + sound[1:899] + bytes([last]) for number, (sound, last) in
              enumerate(zip(DRUMS, [90, 91, 102]))]
    written = b"".join(sounds[number] for number in PATTERN * 2)
    hits = read(timed([(place / HZ, fm(0x2A, value)) for place, value in enumerate(written)], len(written) / HZ)).hits
    assert [hit.start / RATE for hit in hits] == pytest.approx(
        [place * 900 / HZ for place in range(len(PATTERN) * 2)], abs=0.001)
    drums_of = dict(zip(PATTERN, (hit.drum for hit in hits)))
    assert [hit.drum for hit in hits] == [drums_of[number] for number in PATTERN * 2]


def test_a_stream_plays_the_part_of_the_samples_that_it_should() -> None:
    def hit(command: bytes, before: bytes = b"") -> bytes:
        [only] = read(timed([(0, before + command), (0.2, STOP)], 1, set_up())).drums
        return only.samples

    all_samples = b"".join(DRUMS)
    assert hit(start(100, LengthIn.BYTES, 500)) == all_samples[100:600]
    assert hit(start(100, LengthIn.MILLISECONDS, 50)) == all_samples[100:500]
    assert hit(start(4800, LengthIn.REST, 0)) == all_samples[4800:]
    assert hit(start(100, LengthIn.SAMPLES | 0x10, 500)) == all_samples[100:600][::-1]
    assert hit(start(100, LengthIn.SAMPLES, 500), before=b"\x91\x00\x00\x02\x01") == all_samples[101:1101:2]
    assert hit(start(0, LengthIn.SAMPLES, 9999)) == all_samples[:1600]  # until it's stopped


def test_a_stream_can_repeat_its_samples() -> None:
    wave = bytes((128 + 60 * np.sin(np.arange(40) / 40 * 2 * np.pi)).astype(np.uint8))
    tone = start(0, LengthIn.SAMPLES | REPEATS, len(wave))
    samples = drum_samples(wave) + set_up()
    [hit] = (found := read(timed([(0, tone), (0.3, STOP)], 1, samples))).hits
    assert (hit.end / RATE, found.drums[hit.drum].samples, found.drums[hit.drum].repeats) == (
        pytest.approx(0.3, abs=0.001), wave, True)

    roll = read(timed([(0, start_block(0, flags=1)), (0.5, STOP)], 1, set_up()))
    assert [hit.start / RATE for hit in roll.hits] == pytest.approx([0, 0.2, 0.4], abs=0.001)


def test_a_stream_goes_on_while_the_song_loops() -> None:
    [hit] = read(timed([(0.1, start_block(2)), (0.2, b"")], 0.3, set_up())).hits
    assert (hit.end - hit.start) / RATE == pytest.approx(0.3, abs=0.001)


@pytest.mark.parametrize(("chip", "reason"), [
    (b"\x82\x00\x2a", "a second copy"), (b"\x11\x00\x00", "32X"), (b"\x05\x00\x00", "Sega CD")])
def test_a_stream_for_another_console_is_refused(chip: bytes, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        vgm.read(timed([(0, start_block(0))], 1, set_up(chip)))


def packed(kind: int, bits: int, way: int, base: int, count: int, data: bytes) -> bytes:
    """The start of a block of packed samples, and what is in it."""
    return struct.pack("<BIBBBH", kind, count, 8, bits, way, base) + data


@pytest.mark.parametrize(("block", "samples"), [
    (packed(0, 4, 0, 16, 4, b"\x12\x3f"), [17, 18, 19, 31]),
    (packed(0, 4, 1, 1, 4, b"\x12\x3f"), [0x11, 0x21, 0x31, 0xF1]),
    (packed(0, 2, 2, 0, 4, b"\x1b"), [10, 20, 30, 40]),
    (packed(1, 2, 0, 100, 4, b"\x1b"), [110, 130, 160, 200]),
])
def test_packed_samples_are_unpacked(block: bytes, samples: list[int]) -> None:
    tables = Tables()
    for way in (0, 1):
        tables.add(struct.pack("<BBBBH", way, 2 if way == 0 else 0, 8, 2, 4) + bytes((10, 20, 30, 40)))
    assert [*tables.unpack(block)] == samples


def test_a_file_can_have_packed_drums() -> None:
    """With 4 bits for each sample."""
    steps = np.frombuffer(DRUMS[0], np.uint8) >> 4
    data = packed(0, 4, 1, 0, len(steps), bytes(steps[::2] << 4 | steps[1::2]))
    block = b"\x67\x66\x40" + struct.pack("<I", len(data)) + data
    found = read(timed([(0, start(0, LengthIn.REST, 0))], 1, block + b"\x90\x00" + FM_DRUMS + speed(HZ)))
    assert found.drums[0].samples == bytes(steps << 4)


def square_sample(voices: int, skips_repeats: bool) -> bytes:
    """Each sample as the volumes of some voices, whose waves are too high to hear."""
    levels = np.append(10 ** (-0.1 * np.arange(15)), 0)
    events = [(0, bytes((0x50, 0x80 | voice << 5, 0x50, 0))) for voice in range(voices)]
    last = [-1] * voices
    for place, number in enumerate(PATTERN[:8]):
        for sample, value in enumerate(DRUMS[number][:round(BEAT * HZ)]):
            left = value / 255 * voices
            for voice in range(voices):
                volume = int(abs(levels - left / (voices - voice)).argmin())
                left -= levels[volume]
                if volume != last[voice] or not skips_repeats:
                    events.append((place * BEAT + sample / HZ, bytes((0x50, 0x90 | voice << 5 | volume))))
                last[voice] = volume
    return timed(events, 8 * BEAT)


@pytest.mark.parametrize("skips_repeats", [False, True])
@pytest.mark.parametrize("voices", [1, 3])
def test_the_square_wave_chip_can_play_drums(voices: int, skips_repeats: bool) -> None:
    found = read(square_sample(voices, skips_repeats))
    assert [hit.start / RATE for hit in found.hits] == pytest.approx([place * BEAT for place in range(8)], abs=0.002)
    assert {hit.voice for hit in found.hits} == {DRUM_VOICE + 1}
    assert len(dict.fromkeys(zip(PATTERN, [hit.drum for hit in found.hits]))) == len(found.drums) == 3
    assert [(drum.square_voices, round(drum.rate, -1)) for drum in found.drums] == [(voices, HZ)] * 3
    longest = np.frombuffer(found.drums[0].samples, np.uint8)[:1800].astype(float)
    original = np.frombuffer(DRUMS[2], np.uint8).astype(float)
    alike = max(np.corrcoef(longest, original[first:first + len(longest)])[0, 1] for first in range(9))
    assert alike > 0.9


@pytest.mark.parametrize("skips_repeats", [False, True])
def test_square_wave_drums_are_recognized_though_the_game_is_not_always_on_time(skips_repeats: bool) -> None:
    """Some hits also lack a sample. Without repeats, only the time shows how many samples there are."""
    rng = np.random.default_rng(1)
    volumes = 10 ** (-0.1 * np.arange(15))
    events, starts, now, last = [(0, bytes((0x50, 0x80, 0x50, 0)))], [], 0.0, -1
    for place, number in enumerate(PATTERN * 2):
        starts.append(now)
        for sample, value in enumerate(DRUMS[number][:900]):
            volume = int(abs(volumes - value / 255).argmin())
            is_missing = place % 3 == 0 and sample == 300
            if not is_missing and (volume != last or not skips_repeats):
                events.append((now, bytes((0x50, 0x90 | volume))))
                last = volume
            now += rng.choice([3, 4, 5, 20], p=[0.2, 0.5, 0.29, 0.01]) / RATE
    found = read(timed(events, now))
    assert [hit.start / RATE for hit in found.hits] == pytest.approx(starts, abs=0.003)
    assert len(found.drums) == len(set(zip(PATTERN * 2, (hit.drum for hit in found.hits)))) == 3
    assert not any(hit.later_speeds for hit in found.hits)


def test_a_stray_write_is_not_a_drum() -> None:
    assert read(timed([(number / 100, fm(0x2A, 100 + number % 3 * 20)) for number in range(5)], 1)).hits == ()


def test_a_stream_can_play_drums_on_the_square_wave_chip() -> None:
    volumes = np.clip(-10 * np.log10(np.maximum(np.frombuffer(DRUMS[2], np.uint8), 1) / 255), 0, 15).astype(np.uint8)
    stream = b"\x90\x00\x00\x00\x90\x91\x00\x00\x01\x00" + speed(HZ)
    hits = [(beat * 0.5, start_block(0)) for beat in range(2)]
    found = read(timed(hits, 1, drum_samples(bytes(volumes)) + stream + b"\x50\x80\x50\x00"))
    assert [(hit.voice, hit.drum) for hit in found.hits] == [(DRUM_VOICE + 1, 0)] * 2
    assert [hit.start / RATE for hit in found.hits] == pytest.approx([0, 0.5], abs=0.002)


def changing(speeds: list[tuple[float, int]]) -> bytes:
    """A drum that goes to other speeds: when, and samples per second."""
    changes = [(0.5 + time, speed(hz)) for time, hz in speeds[1:]]
    return timed([(0, start_block(2)), (0.5, speed(speeds[0][1]) + start_block(2)), *changes], 1, set_up())


def test_a_drum_can_change_its_speed_within_a_hit() -> None:
    steady, hit = read(changing([(0, 8000), (0.12, 6000), (0.24, 4000)])).hits
    assert (steady.speed, steady.later_speeds) == (1, ())
    assert [(time - hit.start) / RATE for time, _ in hit.speeds] == pytest.approx([0, 0.12, 0.24], abs=0.005)
    assert [speed for _, speed in hit.speeds] == pytest.approx([1, 0.75, 0.5], rel=0.005)


def test_a_drum_that_is_only_uneven_keeps_its_speed() -> None:
    """The game is too fast in the first frame, and too busy in another."""
    steps = [4] * 180 + [5] * 500 + [8] * 40 + [5] * 700
    times = np.cumsum([0, *steps])
    events = [(time / RATE, b"\x80") for time in times[1:]]
    samples = drum_samples(DRUMS[2]) + b"\xe0" + bytes(4)
    [hit] = read(timed(events, 1, samples)).hits
    assert hit.later_speeds == ()


def test_pauses_do_not_make_a_drum_lower() -> None:
    times = np.cumsum([5] * 900 + [80] + [5] * 20 + [80] + [5] * 300)
    events = [(time / RATE, b"\x80") for time in times]
    [drum] = read(timed(events, 1, drum_samples(DRUMS[2]) + b"\xe0" + bytes(4))).drums
    assert drum.rate == pytest.approx(RATE / 5, rel=0.001)


def test_a_drum_is_recorded_with_the_pauses_of_its_most_usual_hit() -> None:
    """The chip holds a sample while the game pauses, so the drum takes that much longer, and that's heard."""
    def times(pauses: Iterable[int]) -> list[int]:
        """When a hit plays each sample, in log steps: one every 5, and 72 more after those where it pauses."""
        pauses = set(pauses)
        return np.cumsum([0, *(77 if sample in pauses else 5 for sample in range(len(DRUMS[2]) - 1))]).tolist()

    usual, unusual = times([900]), times(range(400, 2400, 400))
    events = [(hit / 2, b"\xe0" + bytes(4)) for hit in range(5)]
    events += [(hit / 2 + time / RATE, b"\x80") for hit, own in enumerate([unusual, *[usual] * 4]) for time in own]
    [drum] = read(timed(events, 2.5, drum_samples(DRUMS[2]))).drums
    assert drum.samples == DRUMS[2]
    assert len(render_drum(drum)) / SNES_RATE == pytest.approx((usual[-1] + 5) / RATE, abs=0.0005)
    assert [*drum.times] == usual


def sides(*changes: tuple[float, Speakers]) -> list[tuple[float, bytes]]:
    return [(time, bytes((0x53, 0xB6, speakers))) for time, speakers in changes]


def test_a_drum_can_go_to_another_speaker_within_a_hit() -> None:
    changes = sides((0, Speakers.LEFT), (0.1, Speakers.BOTH), (0.2, Speakers.RIGHT))
    [hit] = read(timed([*changes, (0, start_block(2))], 1, set_up())).hits
    assert hit.speakers == Speakers.LEFT
    assert [(round(time / RATE, 3), speakers) for time, speakers in hit.sides] == [
        (0, Speakers.LEFT), (0.1, Speakers.BOTH), (0.2, Speakers.RIGHT)]


def test_a_drum_ends_when_it_goes_out_of_both_speakers() -> None:
    [hit] = read(timed([*sides((0.1, Speakers.NONE)), (0, start_block(2))], 1, set_up())).hits
    assert (hit.end / RATE, hit.speakers, hit.sides) == (pytest.approx(0.1, abs=0.001), Speakers.BOTH, ())


def port(play: Callable[[float], list[tuple[float, bytes]]]) -> list[str]:
    """The song file for four bars with a note on every beat, and what `play` makes of each one's start."""
    notes = [event for beat in range(16) for event in ((beat / 2, A4 + KEY_ON), (beat / 2 + 0.25, KEY_OFF))]
    hits = [event for beat in range(16) for event in play(beat / 2)]
    return make_port(vgm.read(timed([*notes, *hits], 8, set_up())), "song").text.splitlines()


def test_streamed_and_written_drums_are_ported_like_stored_ones() -> None:
    def stored(time: float) -> list[tuple[float, bytes]]:
        jump = b"\xe0" + struct.pack("<I", len(DRUMS[0]) + len(DRUMS[1]))
        return [(time, jump), *((time + sample / HZ, b"\x80") for sample in range(len(DRUMS[2])))]

    def written(time: float) -> list[tuple[float, bytes]]:
        return [(time + sample / HZ, fm(0x2A, value)) for sample, value in enumerate(DRUMS[2])]

    expected = port(stored)
    assert "[[c]]16" in expected
    assert port(lambda time: [(time, start_block(2))]) == expected
    assert [line for line in port(written) if "[[" in line] == [line for line in expected if "[[" in line]


def test_changes_within_a_hit_are_written_in_its_note() -> None:
    lines = port(lambda time: [(time, speed(8000) + start_block(2)), (time + 0.125, speed(4000)),
                               *sides((time, Speakers.LEFT), (time + 0.25, Speakers.RIGHT))])
    [music] = [line for line in lines if line.startswith("[[") and "y0" in line]
    # An octave down after a sixteenth, and to the other speaker after an eighth. Both are set back for the next note.
    assert music.index("<c") < music.index("y0") < music.index("y20")
