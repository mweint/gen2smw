"""Play logs and single notes on an emulated Genesis (libgme, which worker.js loads)."""

from __future__ import annotations

import gme
import numpy as np
import scipy.signal as ss
from pyodide.ffi import to_js

from gen2smw.reading import vgm, ym2612
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.vgm import Command, Log

SNES_RATE = 32000  # samples per second
SPEED = 1.0004878  # libgme plays this much too slow (measured)


def render_loop(log: Log) -> np.ndarray:
    """Render the song from the second pass on."""
    loop_start = round(log.loop / vgm.RATE * SNES_RATE)
    second_pass = round((log.length - log.loop) / vgm.RATE * SNES_RATE)
    wave = _render(log)
    # The start is in the log twice. Use the second, where the end of the song still rings.
    return np.concatenate([wave[second_pass:second_pass + loop_start], wave[loop_start:second_pass]])


def render_note(note: Note, held: float, seconds: float) -> np.ndarray:
    """Render a note's first pitch, held for `held` seconds."""
    writes = [
        (ym2612.LFO, note.lfo),
        (ym2612.VOICE_3_MODE, 0),
        (ym2612.DAC_ON, 0),
        (ym2612.KEY, 0),
        *ym2612.patch_writes(note.patch, note.attenuation),
        *ym2612.pitch_writes(note.octave, note.hz),
        (ym2612.KEY, 0xF0),  # all four operators of voice 1
    ]
    commands = [Command(0, 0, register, value) for register, value in writes]
    commands.append(Command(round(held * vgm.RATE), 0, ym2612.KEY, 0))
    return _render(Log(tuple(commands), round(seconds * vgm.RATE)))


def _render(log: Log) -> np.ndarray:
    """Render a log in mono, at SNES_RATE."""
    stereo = np.asarray(gme.render(to_js(_file(log)), vgm.RATE, log.length).to_py(), float).reshape(-1, 2)
    mono = stereo.sum(1) / 2 ** 0.5 / 32768  # mixed like ffmpeg does, which DRUM_LEVEL was measured with
    return ss.resample_poly(mono, SNES_RATE // 100, vgm.RATE // 100)


def _file(log: Log) -> bytes:
    """A VGM file that makes up for libgme's speed."""
    commands = tuple(Command(round(time / SPEED), port, register, value)
                     for time, port, register, value in log.commands)
    return vgm.write(Log(commands, round(log.length / SPEED)))
