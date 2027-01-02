"""Play logs and single notes on an emulated Genesis (libgme, which worker.js loads)."""

from __future__ import annotations

import numpy as np
import scipy.signal as ss

from gen2smw.reading.vgm import Command, Log
from gen2smw.reading import vgm

SNES_RATE = 32000  # samples per second
UP, DOWN = SNES_RATE // 100, vgm.RATE // 100  # what turns the emulator's sample rate into the SNES's
RESAMPLING = ss.firwin(20 * DOWN + 1, 1 / DOWN, window=("kaiser", 5.0))  # scipy's own filter for that, made once
SPEED = 1.0004878  # libgme plays this much too slow (measured)


def render(log: Log) -> np.ndarray:
    """Render a log in stereo, at SNES_RATE."""
    import gme
    from pyodide.ffi import to_js

    return _resampled(gme.render(to_js(vgm_file(log)), vgm.RATE, log.length), 2)


def voices(log: Log, numbers: list[int]) -> dict[int, np.ndarray]:
    """Play a log once and get these voices on their own, in mono and as loud as if they were always in both speakers."""
    import gme
    from pyodide.ffi import to_js

    played = gme.voices(to_js(vgm.write(log)), vgm.RATE, log.length, to_js(numbers))
    return {number: _resampled(samples, 1)[:, 0].astype(np.float32) for number, samples in zip(numbers, played)}


def _resampled(samples, channels):
    scale = 2 ** 0.5 / 32768  # as loud as ffmpeg makes a mono mix
    return ss.resample_poly(np.asarray(samples.to_py(), float).reshape(-1, channels) * scale, UP, DOWN, window=RESAMPLING)


def vgm_file(log: Log) -> bytes:
    """A VGM file that makes up for libgme's speed."""
    commands = tuple(Command(round(time / SPEED), port, register, value)
                     for time, port, register, value in log.commands)
    return vgm.write(Log(commands, round(log.length / SPEED), speed=log.speed))
