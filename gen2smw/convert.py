"""Port one song: a .vgm or .vgz file in, an AddmusicK song and its samples out."""

from __future__ import annotations

import io
import itertools
import math
import string
import zipfile
from collections import Counter
from dataclasses import replace
from typing import NamedTuple

import numpy as np
import pyloudnorm
from pyodide.ffi import JsBuffer

from gen2smw import emulator
from gen2smw.emulator import SNES_RATE
from gen2smw.instruments.instrument import Instrument, Played, sample_names
from gen2smw.instruments.make import RecordedSong, record_song
from gen2smw.instruments.sample import TooLoudError
from gen2smw.loops.folding import find_loops
from gen2smw.reading import vgm
from gen2smw.reading.drums import Hit
from gen2smw.reading.sn76489 import SquarePatch
from gen2smw.reading.song import Song, Sound, read_song
from gen2smw.reading.vgm import Log
from gen2smw.reading.ym2612 import Speakers
from gen2smw.score.arrange import arrange
from gen2smw.score.notation import Score
from gen2smw.score.volumes import share_instruments
from gen2smw.score.write import write_score
from gen2smw.song_file.by_tempo import split_by_tempo
from gen2smw.song_file.size import room_for_samples
from gen2smw.song_file.song_file import write_song_file

# LUFS. It's in the middle of 31 ports that people made by hand. Super Mario World's own songs are around -29.
LOUDNESS = -21.0
HIGHEST_PEAK = 1.0  # of full scale; on the SNES, songs have lower peaks than that (measured)
ROUNDING = 1e-6


class Port(NamedTuple):
    """A finished song."""

    text: str
    samples: dict[str, bytes]  # by name
    song: Song
    score: Score
    played: Played
    instruments: list[Instrument]
    names: list[str]  # by instrument; the same for those that only differ in volume


def convert(file: JsBuffer, name: str) -> bytes:
    """Port a song and zip it. `name` is for the files. Raises ValueError for a song we can't port."""
    return _zip(name, make_port(vgm.read(file.to_bytes()), name))


def make_port(log: Log, folder: str, names: list[str] | None = None) -> Port:
    """Port a song. Raises ValueError for one we can't port.

    `folder` is for the samples. `names` are for the instruments, in the order the song uses them.
    """
    song = read_song(log)
    recorded = record_as_loud(song, emulator.render_loop(log))
    room = math.inf
    while True:
        instruments, played = recorded.instruments(room)
        played = arrange(played, instruments, song)
        score, shared, numbers = share_instruments(write_score(song, played, instruments), instruments)
        full_names = _names([_word(sound) for sound in _first_sounds(played, numbers)], shared, names)
        score, shared, full_names = split_by_tempo(score, shared, full_names)
        loops = find_loops(score)
        text = write_song_file(log.tags, folder, score, loops, shared, full_names)
        samples = dict(zip(sample_names(shared, full_names), (made.sample.data for made in shared)))
        room = room_for_samples(text, len(samples))
        if sum(map(len, samples.values())) <= room:
            return Port(text, samples, song, score, played, instruments, [full_names[number] for number in numbers])


def record_as_loud(song: Song, wave: np.ndarray) -> RecordedSong:
    """Record all sounds of a song at the usual loudness, or as close to it as the SNES gets. `wave` is all of it."""
    gain = _gain(wave)
    while True:
        try:
            return record_song(song, gain)
        except TooLoudError as error:
            gain /= error.times + ROUNDING


def _gain(wave: np.ndarray) -> float:
    """How much to turn the original, in stereo, up or down to get to LOUDNESS, or as close as its peak lets it."""
    loudness = pyloudnorm.Meter(SNES_RATE).integrated_loudness(wave)
    return min(10 ** ((LOUDNESS - loudness) / 20), HIGHEST_PEAK / abs(wave).max())


def _first_sounds(played: Played, numbers: list[int]) -> list[Sound]:
    """A sound of each instrument, if `numbers` says which one each of those in `played` has become."""
    first = {numbers[number]: sound for sounds in played.values() for sound, number in sounds}
    return [first[number] for number in sorted(first)]


def _names(words: list[str], instruments: list[Instrument], given: list[str] | None) -> list[str]:
    """Name each instrument. Its name is the same on each side.

    If there are no `given` names, it's called by its word and a letter for its sample: tonea, drumb and so on. Others
    with the same sample are tonea2, tonea3 and so on.
    """
    in_both_speakers = [replace(instrument.without_volume, speakers=Speakers.BOTH) for instrument in instruments]
    different = dict(zip(in_both_speakers, words))
    names = given or _names_by_sample(different)
    if len(names) != len(different):
        raise ValueError(f"there are {len(names)} names, but the song has {len(different)} instruments")
    by_instrument = dict(zip(different, names))
    return [by_instrument[instrument] for instrument in in_both_speakers]


def _names_by_sample(words: dict[Instrument, str]) -> list[str]:
    """Names for instruments with these words."""
    samples = dict.fromkeys(instrument.sample.data for instrument in words)
    letters = 1 if len(samples) <= len(string.ascii_lowercase) else 2
    endings = dict(zip(samples, map("".join, itertools.product(string.ascii_lowercase, repeat=letters))))
    names: list[str] = []
    uses: Counter[str] = Counter()
    for instrument, word in words.items():
        name = word + endings[instrument.sample.data]
        uses[name] += 1
        names.append(name if uses[name] == 1 else f"{name}{uses[name]}")
    return names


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
