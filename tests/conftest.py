"""Stand-ins for the emulator and Pyodide, which only exist in the browser."""

import sys
from types import ModuleType

import numpy as np


class JsBuffer:
    """What Pyodide passes between Python and JavaScript."""

    def __init__(self, data: bytes | np.ndarray) -> None:
        self.data = data

    def to_bytes(self) -> bytes:
        return self.data

    def to_py(self) -> np.ndarray:
        return self.data


def render(file: bytes, rate: int, length: int) -> JsBuffer:
    """Every sound is the same tone. An FM note's is over when the key is let go."""
    from gen2smw.reading import vgm, ym2612  # these need the stand-ins

    commands = [command for command in vgm.read(file).commands if command.port != vgm.SQUARE]
    keys_off = [command.time for command in commands if command.register == ym2612.KEY and command.value < 0x10]
    is_on = np.arange(length) < (keys_off[-1] if keys_off else length)
    tone = 8000 * np.sin(2 * np.pi * 440 * np.arange(length) / rate) * is_on
    return JsBuffer(np.repeat(tone, 2))  # left and right


gme = ModuleType("gme")
gme.render = render
ffi = ModuleType("pyodide.ffi")
ffi.JsBuffer = JsBuffer
ffi.to_js = lambda data: data
sys.modules |= {"gme": gme, "pyodide": ModuleType("pyodide"), "pyodide.ffi": ffi}
