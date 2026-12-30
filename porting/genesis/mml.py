"""Write the song for AddmusicK.

Each Genesis voice gets its own channel. The last two stay free for sound effects, unless a melody needs them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from porting.genesis.channels import BEND, NOW, STILL, TUNINGS, UNBEND, Writer
from porting.genesis.instruments import Instrument
from porting.genesis.samples import MASTER
from porting.genesis.score import Score

FIRST_INSTRUMENT = 30


@dataclass(frozen=True)
class Title:
    title: str
    author: str
    game: str
    porter: str = ""


def check_names(names: list[str]) -> None:
    """AddmusicK replaces names anywhere in the text, so they can't look like notes or each other."""
    for name in names:
        if not re.fullmatch(r"[a-z]{3,}", name):
            raise ValueError(f"instrument name {name!r} needs at least three letters, all lowercase")
        if names.count(name) > 1 or any(other != name and other.startswith(name) for other in names):
            raise ValueError(f"instrument name {name!r} is also the start of another one")


def song(title: Title, folder: str, score: Score, writer: Writer) -> str:
    """The whole song file. `folder` holds the samples."""
    instruments, names = writer.instruments, writer.names
    check_names([*names, *TUNINGS])
    facts = {"title": title.title, "game": title.game, "author": title.author}
    if title.porter:
        facts["comment"] = f"Ported by {title.porter}"
    files = [f'"{name}.brr"' for name in names]
    channels = [line for channel in range(len(score.voices))
                for line in [*_banner(f"Channel {channel}"), *writer.write(channel)]]
    lines = [
        "#amk 2", "", f'#path "{folder}"', "",
        "#spc", "{", *(f'    #{key:<7} "{fact}"' for key, fact in facts.items()), "}", "",
        "#samples", "{", "    #optimized", *(f"    {file}" for file in files), "}", "",
        "#instruments", "{", *_instruments(instruments, files), "}",
        *_banner("Volume / Tempo"),
        f"w{MASTER} t{score.tempo}",
        "$F4$02 ; let go of notes 1 tick early, not 2",  # it toggles, so it stays out of the song's loop
        *_banner("Instruments"),
        *_macros(instruments, names, writer, "\n".join(channels)), *channels]
    return "\n".join(lines) + "\n"


def _banner(text: str) -> list[str]:
    return ["", "", f";{'=' * 24};", f";{text:^24};", f";{'=' * 24};"]


def _instruments(instruments: list[Instrument], files: list[str]) -> list[str]:
    wide = max(map(len, files))
    return [f"    {file:<{wide}} $FF ${0xE0 | made.sample.fade:02X} $B8 ${made.tuning >> 8:02X} "
            f"${made.tuning & 255:02X} ; @{i}"
            for i, (file, made) in enumerate(zip(files, instruments), FIRST_INSTRUMENT)]


def _macros(instruments: list[Instrument], names: list[str], writer: Writer, text: str) -> list[str]:
    """What each instrument's name stands for in the text of the channels."""
    tunings = [name for name in TUNINGS if re.search(rf"\b{name}\b", text)]
    wide, macros = max(map(len, [*names, *tunings])), []
    for i, (name, made) in enumerate(zip(names, instruments)):
        manner = "" if i in writer.steady else writer.manner(i)
        words = f"@{i + FIRST_INSTRUMENT}", f"v{made.sample.volume}", manner, writer.pitch(i)
        macros.append(f'"{name:<{wide}} = {" ".join(filter(None, words))}"')
    macros += [f'"{name:<{wide}} = {TUNINGS[name]}"' for name in tunings]
    notes = {STILL: "no vibrato, but it lets $EE bend a note that is playing",
             BEND: "a semitone down and up again, so that $EE can bend a note down",
             UNBEND: "back to normal after that"}
    used = {command: what for command, what in notes.items() if command in "".join(macros)}
    if writer.early:
        used[NOW] = "a slide to the same note, so that $EE can bend it before the vibrato starts"
    return [*(f"; {command}: {what}" for command, what in used.items()), *macros]
