"""Play logs and single notes on an emulated Genesis (libgme, which worker.js loads)."""

from __future__ import annotations

import math

import gme
import numpy as np
import scipy.signal as ss
from pyodide.ffi import to_js

from gen2smw.reading import sn76489, vgm, ym2612
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.sn76489 import Waveform
from gen2smw.reading.vgm import Command, Log

SNES_RATE = 32000  # samples per second
SPEED = 1.0004878  # libgme plays this much too slow (measured)


def render_loop(log: Log) -> np.ndarray:
    """Render the song in stereo from the second pass on, or all of it if it ends."""
    wave = render(log)
    if log.loop is None:
        return wave
    loop_start = round(log.loop / vgm.RATE * SNES_RATE)
    second_pass = round((log.length - log.loop) / vgm.RATE * SNES_RATE)
    # The start is in the log twice. Use the second, where the end of the song still rings.
    return np.concatenate([wave[second_pass:second_pass + loop_start], wave[loop_start:second_pass]])


def render_note(note: Note, held: float, seconds: float) -> np.ndarray:
    """Render a note in mono, held for `held` seconds, after what the chip played before it."""
    voice = ym2612.SPECIAL_VOICE if note.operator_pitches else 0
    writes = [
        (ym2612.LFO, note.lfo),
        (ym2612.VOICE_3_MODE, ym2612.SPECIAL_MODE if note.operator_pitches else 0),
        (ym2612.DAC_ON, 0),
        (ym2612.KEY, voice),
        *ym2612.patch_writes(note.patch, note.attenuation, voice),
        *ym2612.pitch_writes(note.octave, note.hz, voice),
    ]
    for pitch, place in zip(note.operator_pitches, ym2612.OPERATOR_PLACES):
        writes += ym2612.pitch_writes(*pitch, place)
    writes.append((ym2612.KEY, note.patch.started << 4 | voice))
    commands = [Command(0, 0, register, value) for register, value in writes]
    start = 0
    if note.before:
        start = round((note.before.held + note.before.released) * vgm.RATE)
        let_go = Command(round(note.before.held * vgm.RATE), 0, ym2612.KEY, voice)
        commands += [let_go, commands[-1]._replace(time=start)]
    for time, hz in note.pitches[1:]:
        octave = note.octave + round(math.log2(hz / note.hz))
        commands += [Command(start + time - note.start, 0, register, value)
                     for register, value in ym2612.pitch_writes(octave, hz, voice)]
    commands.append(Command(start + round(held * vgm.RATE), 0, ym2612.KEY, voice))
    commands.sort(key=lambda command: command.time)
    wave = render(Log(tuple(commands), start + round(seconds * vgm.RATE))).mean(1)
    return wave[round(start / vgm.RATE * SNES_RATE):]


def render_square(waveform: Waveform, hz: float, seconds: float) -> np.ndarray:
    """Render a sound of the square-wave chip in mono, at full volume."""
    commands = tuple(Command(0, vgm.SQUARE, register, value) for register, value in sn76489.sound_writes(waveform, hz))
    return render(Log(commands, round(seconds * vgm.RATE))).mean(1)


def render(log: Log) -> np.ndarray:
    """Render a log in stereo, at SNES_RATE."""
    stereo = np.asarray(gme.render(to_js(vgm_file(log)), vgm.RATE, log.length).to_py(), float).reshape(-1, 2)
    scale = 2 ** 0.5 / 32768  # as loud as ffmpeg makes a mono mix, which DRUM_LEVEL was measured with
    return ss.resample_poly(stereo * scale, SNES_RATE // 100, vgm.RATE // 100)


def vgm_file(log: Log) -> bytes:
    """A VGM file that makes up for libgme's speed."""
    commands = tuple(Command(round(time / SPEED), port, register, value)
                     for time, port, register, value in log.commands)
    return vgm.write(Log(commands, round(log.length / SPEED), speed=log.speed))
