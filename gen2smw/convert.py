"""Port one song: a .vgm or .vgz file in, an AddmusicK song and its samples out."""

from __future__ import annotations

import io
import itertools
import math
import string
import zipfile
from dataclasses import replace
from typing import NamedTuple

import numpy as np
import pyloudnorm
from pyodide.ffi import JsBuffer

from gen2smw import emulator
from gen2smw.emulator import SNES_RATE
from gen2smw.instruments.instrument import Instrument, Played, sample_names
from gen2smw.instruments.make import record_song
from gen2smw.loops.folding import find_loops
from gen2smw.reading import vgm
from gen2smw.reading.drums import Hit
from gen2smw.reading.sn76489 import SquarePatch
from gen2smw.reading.song import Song, Sound, read_song
from gen2smw.reading.vgm import Log
from gen2smw.reading.ym2612 import Speakers
from gen2smw.score.arrange import arrange
from gen2smw.score.notation import Score
from gen2smw.score.write import write_score
from gen2smw.song_file.size import room_for_samples
from gen2smw.song_file.song_file import write_song_file

LOUDNESS = -28.0  # LUFS, on the loud side for Super Mario World


class Port(NamedTuple):
    """A finished song."""

    text: str
    samples: dict[str, bytes]  # by name
    song: Song
    score: Score
    played: Played
    instruments: list[Instrument]
    names: list[str]  # by instrument


def convert(file: JsBuffer, name: str) -> bytes:
    """Port a song and zip it. `name` is for the files. Raises ValueError for a song we can't port."""
    return _zip(name, make_port(vgm.read(file.to_bytes()), name))


def make_port(log: Log, folder: str, names: list[str] | None = None) -> Port:
    """Port a song. Raises ValueError for one we can't port.

    `folder` is for the samples. `names` are for the instruments, in the order the song uses them.
    """
    song = read_song(log)
    recorded = record_song(song, _gain(emulator.render_loop(log)))
    room = math.inf
    while True:
        instruments, played = recorded.instruments(room)
        played = arrange(played, instruments, song)
        score = write_score(song, played, instruments)
        loops = find_loops(score)
        full_names = _names(played, instruments, names)
        text = write_song_file(log.tags, folder, score, loops, instruments, full_names)
        samples = dict(zip(sample_names(instruments, full_names), (made.sample.data for made in instruments)))
        room = room_for_samples(text, len(samples))
        if sum(map(len, samples.values())) <= room:
            return Port(text, samples, song, score, played, instruments, full_names)


def _gain(wave: np.ndarray) -> float:
    """How much to turn the original, in stereo, up or down to get to LOUDNESS."""
    loudness = pyloudnorm.Meter(SNES_RATE).integrated_loudness(wave)
    return 10 ** ((LOUDNESS - loudness) / 20)


def _names(played: Played, instruments: list[Instrument], given: list[str] | None) -> list[str]:
    """Name each instrument. Its name is the same on each side.

    If there are no `given` names, it's called by what it is and a letter: tonea, drumb and so on.
    """
    words = {number: _word(sound) for sounds in played.values() for sound, number in sounds}
    in_both_speakers = [replace(instrument, speakers=Speakers.BOTH) for instrument in instruments]
    different = {instrument: words[number] for number, instrument in enumerate(in_both_speakers)}
    letters = 1 if len(different) <= len(string.ascii_lowercase) else 2
    endings = itertools.product(string.ascii_lowercase, repeat=letters)
    names = given or [word + "".join(ending) for word, ending in zip(different.values(), endings)]
    if len(names) != len(different):
        raise ValueError(f"there are {len(names)} names, but the song has {len(different)} instruments")
    by_instrument = dict(zip(different, names))
    return [by_instrument[instrument] for instrument in in_both_speakers]


def _word(sound: Sound) -> str:
    if isinstance(sound, Hit):
        return "drum"
    return sound.patch.waveform.value if isinstance(sound.patch, SquarePatch) else "tone"


def _zip(name: str, port: Port) -> bytes:
    """The song file, and a folder with its samples."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as file:
        file.writestr(f"{name}.txt", port.text)
        for sample, data in port.samples.items():
            file.writestr(f"{name}/{sample}.brr", data)
    return out.getvalue()
