"""How much of the SNES's sound memory a song takes up. AddmusicK can't run here, so its bytes are counted."""

from __future__ import annotations

import re

from gen2smw.song_file.note_lengths import PLAIN_LENGTHS, TRIPLETS

# The bytes that AddmusicK leaves for a song and its samples. The last 256 have to stay free, because its driver writes
# the first four of them even without echo.
ROOM = 41300
SAMPLE_ENTRY = 4  # bytes for where a sample is
INSTRUMENT = 6  # bytes
POINTERS = 26  # bytes for where the channels are, and for two commands that AddmusicK adds
INTRO = 20  # more bytes for the same if the song has an intro

LENGTH = r"(?:=?\d+)?\.*(?![\d.])"
COMMAND_BYTES = {
    r"\$DD\$..\$..\s*(?:o\d|[<>])*[a-g][+-]?": 4,  # a slide to a note, which has no length
    r"\$..": 1,
    r"[@tvwy]\d+": 2,
    r"\(!\d+,[^)]*\)": 5,  # a phrase that AddmusicK runs by itself
    r"\(!\d+\)": -4,  # what that is; unlike other phrases, it isn't played there
}
# After these, the next note says its length and its q again.
RESTART_BYTES = {
    r"q..": 0,
    r"\[\[|\]\]\d*": 2,
    r"\(\d+\)(?!\[)\d*": 4,  # a phrase that's played again
    r"\(\d+\)|\[|/": 0,
    r"\]\d*": 5,
    r"#\d": 1,  # a channel, for its end
}
COMMAND, RESTART = (re.compile("|".join(f"({command})" for command in table))
                    for table in (COMMAND_BYTES, RESTART_BYTES))
PIECE = re.compile("|".join([
    f"(?P<command>{COMMAND.pattern})", f"(?P<restart>{RESTART.pattern})", f"l(?P<default>{LENGTH})",
    rf"(?P<note>r{LENGTH}(?:\s*[r^]{LENGTH})*|[a-g^][+-]?{LENGTH}(?:\s*\^{LENGTH}(?!\s*\$DD))*)"]))
TICKS = {text: ticks for lengths in (PLAIN_LENGTHS, TRIPLETS) for ticks, text in lengths.items()}
LONGEST, LONG = 0x7F, 0x60  # ticks: AddmusicK ties notes of this length together for a longer one


def room_for_samples(text: str, count: int) -> int:
    """How many bytes a song file leaves for so many samples."""
    return ROOM - song_bytes(text) - SAMPLE_ENTRY * count


def song_bytes(text: str) -> int:
    """How many bytes AddmusicK makes of a song file, without its samples."""
    instruments, commands = text.split("#instruments", 1)[1].split("}", 1)
    commands = _without_names(commands)
    size = POINTERS + INSTRUMENT * instruments.count(".brr") + INTRO * ("/" in commands)
    default = last = 0  # how many ticks a note has if it doesn't say so, and how many the last one had
    for piece in PIECE.finditer(commands):
        if piece["command"]:
            size += _bytes_of(COMMAND.match(commands, piece.start()), COMMAND_BYTES)
        elif piece["restart"]:
            size += _bytes_of(RESTART.match(commands, piece.start()), RESTART_BYTES)
            last = 0
        elif piece["default"]:
            default = ticks_of(piece["default"], default)
        else:
            ticks = sum(ticks_of(length, default) for length in re.split(r"\s*[a-gr^][+-]?", piece["note"])[1:])
            added, last = _note_bytes(ticks, last)
            size += added
    return size


def _without_names(commands: str) -> str:
    """The commands with what the names in them stand for, and without comments."""
    commands = re.sub(r";.*", "", commands)
    macros = dict(re.findall(r'"(\w+)\s*=\s*(.*)"', commands))
    words = re.compile("|".join(sorted(macros, key=len, reverse=True)) or "(?!)")
    return words.sub(lambda word: macros[word[0]], re.sub(r'".*"', "", commands))


def _bytes_of(match: re.Match[str], table: dict[str, int]) -> int:
    return list(table.values())[match.lastindex - 1]


def ticks_of(length: str, default: int) -> int:
    """How many ticks a written length has. `default` is for a note that doesn't say it."""
    if not length:
        return default
    return int(length[1:]) if length[0] == "=" else TICKS[length]


def _note_bytes(ticks: int, last: int) -> tuple[int, int]:
    """The bytes of a note, and the length that the next one doesn't have to say again.

    `last` is that length for this one, or 0 if it has to say its length and its q.
    """
    says_q = not last
    if ticks <= LONGEST:
        return 1 + (ticks != last) + says_q, ticks
    ties = (ticks - 1) // LONG
    rest = ticks - LONG * ties
    return 2 + says_q + ties - 1 + 1 + (rest != LONG), rest
