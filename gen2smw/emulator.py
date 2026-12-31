"""Play logs and single notes on an emulated Genesis (libgme, which worker.js loads)."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace
from functools import lru_cache
from itertools import pairwise
from typing import NamedTuple

import gme
import numpy as np
import scipy.signal as ss
from pyodide.ffi import to_js

from gen2smw.reading import drums, sn76489, vgm, ym2612
from gen2smw.reading.drums import Drum
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.held_sound import Change, moved_pitch
from gen2smw.reading.sn76489 import Waveform
from gen2smw.reading.square_samples import SILENCE, read_samples
from gen2smw.reading.vgm import Command, Log
from gen2smw.reading.ym2612 import Pitch, Speakers

SNES_RATE = 32000  # samples per second
UP, DOWN = SNES_RATE // 100, vgm.RATE // 100  # what turns the emulator's sample rate into the SNES's
RESAMPLING = ss.firwin(20 * DOWN + 1, 1 / DOWN, window=("kaiser", 5.0))  # scipy's own filter for that, made once
SPEED = 1.0004878  # libgme plays this much too slow (measured)
LAST_NOTES = 32  # to remember; more take up a lot of memory if they're long
SQUARE_SAMPLES = 0.51  # how loud each voice of the square-wave chip plays samples, compared with the FM chip (measured)


def render_loop(log: Log) -> np.ndarray:
    """Render the song in stereo from the second pass on, or all of it if it ends."""
    wave = render(log)
    wave = wave + _square_samples(log, len(wave))[:, None] - _drums_left_out(log, len(wave))
    if log.loop is None:
        return wave
    loop_start = round(log.loop / vgm.RATE * SNES_RATE)
    second_pass = round((log.length - log.loop) / vgm.RATE * SNES_RATE)
    # The start is in the log twice. Use the second, where the end of the song still rings.
    return np.concatenate([wave[second_pass:second_pass + loop_start], wave[loop_start:second_pass]])


def _square_samples(log: Log, count: int) -> np.ndarray:
    """The samples that the square-wave chip plays. libgme leaves out waves that are too high to hear."""
    samples = read_samples(log)
    if not samples.hits:
        return np.zeros(count)
    writes = [write for hit in samples.hits for write in (*zip(hit.times, hit.samples), (hit.end, SILENCE))]
    return _render_samples(writes, log.length) * len(samples.voices) * SQUARE_SAMPLES


def _drums_left_out(log: Log, count: int) -> np.ndarray:
    """The drums in the speakers that the game doesn't play them in. libgme always plays them in both."""
    times, speakers = zip(*drums.read_panning(log))
    is_drum = {(vgm.SAMPLE, 0), (0, ym2612.DAC), (0, ym2612.DAC_ON)}
    commands = tuple(command for command in log.commands if (command.port, command.register) in is_drum)
    if set(speakers) == {Speakers.BOTH} or not commands:
        return np.zeros((count, 2))
    changes = np.searchsorted(times, np.arange(count) / SNES_RATE * vgm.RATE, "right") - 1
    is_out = np.array([[not side & Speakers.LEFT, not side & Speakers.RIGHT] for side in speakers])[changes]
    return render(replace(log, commands=commands)) * is_out


@lru_cache(LAST_NOTES)
def render_note(note: Note, held: float, seconds: float) -> np.ndarray:
    """Render a note in mono, held for `held` seconds, after what the chip played before it.

    The last ones are remembered, because the ways to make an instrument all start with the same recordings.
    """
    voice = ym2612.SPECIAL_VOICE if any(sound.operator_pitches for sound in note.instruments) else 0
    parts = _parts(note, voice)
    off = (ym2612.VOICE_3_MODE, 0) if note.patch.is_timed else (ym2612.KEY, voice)
    commands, pressed = [], 0
    for before in note.before.notes if note.before else ():
        earlier = _parts(replace(note, patch=before.patch, changes=()), voice)[0] if before.patch else parts[0]
        commands += [Command(pressed, 0, register, value) for register, value in earlier.start]
        let_go = pressed + round(before.held * vgm.RATE)
        pressed = let_go + round(before.released * vgm.RATE)
        commands.append(Command(let_go, 0, *off))
    commands += [Command(pressed, 0, register, value) for register, value in parts[0].start]
    commands += [Command(pressed + part.after, 0, register, value)
                 for before, part in pairwise(parts) for register, value in part.writes_after(before)]
    start = pressed + note.since
    commands.append(Command(start + round(held * vgm.RATE), 0, *off))
    commands.sort(key=lambda command: command.time)
    wave = render(Log(tuple(commands), start + round(seconds * vgm.RATE))).mean(1)
    wave.flags.writeable = False
    return wave[round(start / vgm.RATE * SNES_RATE):]


class _Part(NamedTuple):
    """What the registers hold for a while during a note."""

    after: int  # log steps after the key was pressed
    settings: dict[int, int]
    pitches: list[tuple[int, int]]
    started: int  # the operators that are on, as the bits in KEY
    struck: int  # and those that start again
    is_timed: bool

    @property
    def start(self) -> Iterator[tuple[int, int]]:
        """The registers and values that start a note with it."""
        yield from self.settings.items()
        yield from self.pitches
        if self.is_timed:
            yield ym2612.VOICE_3_MODE, ym2612.TIMED_MODE | ym2612.TIMER_ON
        else:
            yield ym2612.KEY, self.started << 4 | self.settings[ym2612.KEY]

    def writes_after(self, before: _Part) -> Iterator[tuple[int, int]]:
        """The registers and values that change."""
        yield from self.settings.items() - before.settings.items()
        if self.pitches != before.pitches:
            yield from self.pitches  # all, because the chip only has one place to keep the high half of a pitch
        if self.struck or self.started != before.started:
            voice = self.settings[ym2612.KEY]
            yield ym2612.KEY, (self.started & ~self.struck) << 4 | voice
            yield ym2612.KEY, self.started << 4 | voice


def _parts(note: Note, voice: int) -> list[_Part]:
    """What the registers hold from its start on, and each time that it bends or that its instrument changes."""
    bends = {time - note.start + note.since: hz for time, hz in note.pitches[1:]}
    changes = {sound.after: sound for sound in note.instruments[1:]}
    sound, hz, parts = note.instruments[0], note.hz, []
    for after in sorted({0, *bends, *changes}):
        sound, hz = changes.get(after, sound), bends.get(after, hz)
        octave = note.octave + round(math.log2(hz / note.hz))
        settings = {
            ym2612.LFO: sound.lfo,
            ym2612.VOICE_3_MODE: ym2612.SPECIAL_MODE if voice and not note.patch.is_timed else 0,
            ym2612.DAC_ON: 0,
            ym2612.KEY: voice,
            **dict(ym2612.patch_writes(sound.patch, note.attenuation + sound.softer, voice)),
        }
        pitches = _pitch_writes(sound, (octave, hz), hz / note.hz, voice)
        struck = sound.struck if after in changes else 0
        parts.append(_Part(after, settings, pitches, sound.patch.started, struck, sound.patch.is_timed))
    return parts


def _pitch_writes(sound: Change, pitch: Pitch, times: float, voice: int) -> list[tuple[int, int]]:
    """The registers and values for a pitch, and for those of its operators, which move up so many times too."""
    if sound.patch.is_timed:
        writes, own = ym2612.timer_writes(pitch[1]), sound.operator_pitches
    else:
        writes, own = ym2612.pitch_writes(*pitch, voice), [moved_pitch(one, times) for one in sound.operator_pitches]
        if voice and not own:
            own = [pitch] * len(ym2612.OPERATOR_PLACES)
    return [*writes, *(write for one, place in zip(own, [*ym2612.OPERATOR_PLACES, voice])
                       for write in ym2612.pitch_writes(*one, place))]


def render_drum(drum: Drum, times: int = 1) -> np.ndarray:
    """Render a drum in mono, as its fastest hits play it: so many times in a row if it repeats."""
    count = times * len(drum.samples)
    at = drum.times or np.round(np.arange(count) * (vgm.RATE / drum.rate)).astype(int).tolist()
    wave = _render_samples([*zip(at, drum.samples * times)], round(times * drum.seconds * vgm.RATE))
    return wave * drum.square_voices * SQUARE_SAMPLES if drum.square_voices else wave


def _render_samples(writes: list[tuple[int, int]], length: int) -> np.ndarray:
    """Render what the FM chip makes of samples, in mono. `writes` are log steps and unsigned 8-bit samples."""
    commands = [Command(0, 0, ym2612.DAC_ON, 0x80), Command(0, 0, ym2612.DAC, SILENCE)]
    commands += [Command(time, 0, ym2612.DAC, sample) for time, sample in writes]
    return render(Log(tuple(commands), length)).mean(1)


def render_square(waveform: Waveform, hz: float, seconds: float) -> np.ndarray:
    """Render a sound of the square-wave chip in mono, at full volume."""
    commands = tuple(Command(0, vgm.SQUARE, register, value) for register, value in sn76489.sound_writes(waveform, hz))
    return render(Log(commands, round(seconds * vgm.RATE))).mean(1)


def render(log: Log) -> np.ndarray:
    """Render a log in stereo, at SNES_RATE."""
    stereo = np.asarray(gme.render(to_js(vgm_file(log)), vgm.RATE, log.length).to_py(), float).reshape(-1, 2)
    scale = 2 ** 0.5 / 32768  # as loud as ffmpeg makes a mono mix
    return ss.resample_poly(stereo * scale, UP, DOWN, window=RESAMPLING)


def vgm_file(log: Log) -> bytes:
    """A VGM file that makes up for libgme's speed."""
    commands = tuple(Command(round(time / SPEED), port, register, value)
                     for time, port, register, value in log.commands)
    return vgm.write(Log(commands, round(log.length / SPEED), speed=log.speed))
