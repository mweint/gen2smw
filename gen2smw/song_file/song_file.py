"""Write the text file that AddmusicK makes a song from: its title, samples, instruments, macros and channels."""

from __future__ import annotations

from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.sample import SONG_VOLUME
from gen2smw.loops.steps import Parts
from gen2smw.reading.vgm import Tags
from gen2smw.score.notation import Score
from gen2smw.song_file.channels import write_channels
from gen2smw.song_file.macros import FIRST_INSTRUMENT, write_macros
from gen2smw.song_file.song_facts import SongFacts


def write_song_file(tags: Tags, folder: str, score: Score, channels: list[Parts], instruments: list[Instrument],
                    names: list[str]) -> str:
    """The whole song file. `folder` holds the samples, and `names` are for the instruments."""
    files = [f'"{name}.brr"' for name in names]
    song = SongFacts(score, channels, instruments, names)
    channel_lines, manners = write_channels(song)
    channel_sections = [line for number, lines in enumerate(channel_lines)
                        for line in [*_banner(f"Channel {number}"), *lines]]
    text = [
        "#amk 2", "",
        f'#path "{folder}"', "",
        *_block("#spc", [f'#title   "{tags.title}"', f'#game    "{tags.game}"', f'#author  "{tags.author}"']), "",
        *_block("#samples", ["#optimized", *files]), "",
        *_block("#instruments", _instruments(instruments, files)),
        *_banner("Volume / Tempo"),
        f"w{SONG_VOLUME} t{score.tempo}",
        "$F4$02 ; let go of notes 1 tick early, not 2",  # it toggles, so it stays out of the song's loop
        *_banner("Instruments"),
        *write_macros(song, manners),
        *channel_sections,
    ]
    return "\n".join(text) + "\n"


def _block(name: str, lines: list[str]) -> list[str]:
    return [name, "{", *(f"    {line}" for line in lines), "}"]


def _banner(text: str) -> list[str]:
    return ["", "", f";{'=' * 24};", f";{text:^24};", f";{'=' * 24};"]


def _instruments(instruments: list[Instrument], files: list[str]) -> list[str]:
    """Each sample with its envelope and tuning."""
    width = max(map(len, files))
    lines = []
    for number, (file, instrument) in enumerate(zip(files, instruments), FIRST_INSTRUMENT):
        sustain = 0xE0 | instrument.sample.sustain_rate
        lines.append(f"{file:<{width}} $FF ${sustain:02X} $B8 ${instrument.multiplier >> 8:02X} "
                     f"${instrument.multiplier & 255:02X} ; @{number}")
    return lines
