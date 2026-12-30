"""Port one song: a .vgm or .vgz file in, a zip with the AddmusicK song and its samples out."""

from __future__ import annotations

import io
import itertools
import string
import zipfile

import numpy as np
import pyloudnorm
from pyodide.ffi import JsBuffer

from porting.genesis import arrange, chip, instruments, mml, performance, score, vgm
from porting.genesis.channels import Writer
from porting.genesis.drums import Hit
from porting.genesis.instruments import Played

LOUDNESS = -28.0  # LUFS, on the loud side for Super Mario World
TOPS = range(9600, 4200, -600)  # Hz; go lower if the samples don't fit
# What AddmusicK leaves for the song and its samples, in bytes. It can't run here, so we count each letter of
# the song as a byte, which is more than it takes up.
ROOM = 51000


def convert(file: JsBuffer, name: str) -> bytes:
    """Port a song. `name` is for the files. Raises ValueError for a song we can't port."""
    log = vgm.read(file.to_bytes())
    song = performance.one_pass(log)
    gain = _gain(chip.render_loop(log))
    for top in TOPS:
        made, played = instruments.make(song, gain, top)
        song, played = arrange.arrange(song, played, made)
        written = score.write(song, played, made)
        names = _names(played)
        text = mml.song(mml.Title(log.title, log.author, log.game), name, written, Writer(written, made, names))
        if len(text) + sum(len(instrument.sample.data) for instrument in made) <= ROOM:
            return _zip(name, text, {name: instrument.sample.data for name, instrument in zip(names, made)})
    raise ValueError("the song and its samples don't fit in the SNES's sound memory")


def _gain(song: np.ndarray) -> float:
    """How much to turn the original up or down."""
    loudness = pyloudnorm.Meter(chip.RATE).integrated_loudness(np.column_stack([song, song]))
    return 10 ** ((LOUDNESS - loudness) / 20)


def _names(played: Played) -> list[str]:
    is_drum = {number: isinstance(sound, Hit) for sounds in played.values() for sound, number in sounds}
    endings = itertools.product(string.ascii_lowercase, repeat=1 if len(is_drum) <= 26 else 2)
    return [("drum" if is_drum[i] else "tone") + "".join(end) for i, end in zip(range(len(is_drum)), endings)]


def _zip(name: str, text: str, samples: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as file:
        file.writestr(f"{name}.txt", text)
        for sample, data in samples.items():
            file.writestr(f"{name}/{sample}.brr", data)
    return out.getvalue()
