"""Port one song: a .vgm or .vgz file in, a zip with the AddmusicK song and its samples out."""

from __future__ import annotations

import io
import itertools
import string
import zipfile

import numpy as np
import pyloudnorm
from pyodide.ffi import JsBuffer

from gen2smw import emulator
from gen2smw.emulator import SNES_RATE
from gen2smw.instruments.instrument import Played
from gen2smw.instruments.make import make_instruments
from gen2smw.loops.folding import find_loops
from gen2smw.reading import vgm
from gen2smw.reading.drums import Hit
from gen2smw.reading.song import read_song
from gen2smw.score.arrange import arrange
from gen2smw.score.write import write_score
from gen2smw.song_file.song_file import write_song_file

LOUDNESS = -28.0  # LUFS, on the loud side for Super Mario World
TOPS = range(9600, 4200, -600)  # Hz; the highest frequency to keep, lower if the samples don't fit
# What AddmusicK leaves for the song and its samples, in bytes. It can't run here, so we count each letter of
# the song as a byte, which is more than it takes up.
ROOM = 51000


def convert(file: JsBuffer, name: str) -> bytes:
    """Port a song. `name` is for the files. Raises ValueError for a song we can't port."""
    log = vgm.read(file.to_bytes())
    song = read_song(log)
    gain = _gain(emulator.render_loop(log))
    for top in TOPS:
        instruments, played = make_instruments(song, gain, top)
        played = arrange(played, instruments, song.seconds)
        score = write_score(song, played, instruments)
        loops = find_loops(score)
        names = _names(played)
        text = write_song_file(log.tags, name, score, loops, instruments, names)
        samples = [instrument.sample.data for instrument in instruments]
        if len(text) + sum(map(len, samples)) <= ROOM:
            return _zip(name, text, dict(zip(names, samples)))
    raise ValueError("the song and its samples don't fit in the SNES's sound memory")


def _gain(wave: np.ndarray) -> float:
    """How much to turn the original up or down to get to LOUDNESS."""
    loudness = pyloudnorm.Meter(SNES_RATE).integrated_loudness(np.column_stack([wave, wave]))
    return 10 ** ((LOUDNESS - loudness) / 20)


def _names(played: Played) -> list[str]:
    """Name each instrument's sample by what it is and a letter: tonea, drumb and so on."""
    is_drum = {number: isinstance(sound, Hit) for sounds in played.values() for sound, number in sounds}
    letters = 1 if len(is_drum) <= len(string.ascii_lowercase) else 2
    endings = itertools.product(string.ascii_lowercase, repeat=letters)
    return [("drum" if is_drum[number] else "tone") + "".join(ending)
            for number, ending in zip(range(len(is_drum)), endings)]


def _zip(name: str, text: str, samples: dict[str, bytes]) -> bytes:
    """The song file, and a folder with its samples."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as file:
        file.writestr(f"{name}.txt", text)
        for sample, data in samples.items():
            file.writestr(f"{name}/{sample}.brr", data)
    return out.getvalue()
