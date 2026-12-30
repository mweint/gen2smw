"""Write the text file that AddmusicK makes a song from: its title, samples, instruments, macros and channels."""

from __future__ import annotations

from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.sample import SONG_VOLUME
from gen2smw.loops.steps import Parts
from gen2smw.reading.vgm import Tags
from gen2smw.score.notation import Score
from gen2smw.song_file.channels import write_channels
from gen2smw.song_file.codes import write_codes
from gen2smw.song_file.late_channels import late_channels
from gen2smw.song_file.macros import FIRST_INSTRUMENT, write_macros
from gen2smw.song_file.song_facts import SongFacts


def write_song_file(tags: Tags, folder: str, score: Score, channels: list[Parts], instruments: list[Instrument],
                    names: list[str]) -> str:
    """The whole song file. `folder` holds the samples, and `names` are for the instruments."""
    song = SongFacts(score, channels, instruments, names)
    channel_lines, words = write_channels(song, late_channels(song, score))
    macros, comments = write_macros(song, words)
    channel_sections = [line for number, lines in enumerate(channel_lines)
                        for line in [*_banner(f"Channel {number}"), *lines]]
    for command, comment in comments.items():
        first = next(number for number, line in enumerate(channel_sections) if command in line)
        channel_sections.insert(first, comment)
    text = [
        "#amk 2", "",
        f'#path "{folder}"', "",
        *_block("#spc", _facts(tags)), "",
        *(["? ; play it once, without a loop", ""] if score.loop is None else []),
        *_block("#samples", ["#optimized", *(f'"{sample}.brr"' for sample in song.samples)]), "",
        *_block("#instruments", [f"{line} ; @{number}" for number, line
                                 in enumerate(song.instrument_lines, FIRST_INSTRUMENT)]),
        *_banner("Volume / Tempo"),
        f"w{SONG_VOLUME} t{score.tempo}",
        "$F4$02 ; let go of notes 1 tick early, not 2",  # it toggles, so it stays out of the song's loop
        *(["", *write_codes(song.codes)] if any(song.codes) else []),
        *([*_banner("Instruments"), *macros] if words else []),
        *channel_sections,
    ]
    return "\n".join(text) + "\n"


def _facts(tags: Tags) -> list[str]:
    facts = [f'#title   "{tags.title}"', f'#game    "{tags.game}"', f'#author  "{tags.author}"']
    return [*facts, f'#comment "Ported by {tags.porter}"'] if tags.porter else facts


def _block(name: str, lines: list[str]) -> list[str]:
    return [name, "{", *(f"    {line}" for line in lines), "}"]


def _banner(text: str) -> list[str]:
    return ["", "", f";{'=' * 24};", f";{text:^24};", f";{'=' * 24};"]
