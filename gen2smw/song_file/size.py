"""How much of the SNES's sound memory a song takes up. AddmusicK can't run here, so its bytes are counted."""

from __future__ import annotations

import re

# The bytes that AddmusicK leaves for a song and its samples. The last 256 have to stay free, because its driver writes
# the first four of them even without echo.
ROOM = 41300
SAMPLE_ENTRY = 4  # bytes for where a sample is
INSTRUMENT = 6  # bytes
POINTERS = 50  # bytes; at most, for where the channels are

# The most bytes that each command takes. After a loop, the next note says its length again.
COMMAND_BYTES = {
    r"\$..": 1,
    r"q..": 2,
    r"[@tvwy]\d+": 2,
    r"\(\d+\)\d*": 5,  # a phrase that's played again
    r"\(!\d+,": 5,  # a phrase that AddmusicK runs by itself
    r"\[\[|\]\]\d*": 3,
    r"\[": 1,
    r"\]\d*": 6,
    r"[a-gr^][+-]?(?:=\d{3}|1(?!\d)|2\.)\.*": 4,  # a long note, which is written as two
    r"[a-gr^][+-]?=?\d+\.*": 2,
    r"[a-gr^][+-]?": 1,
}
COMMAND = re.compile("|".join(f"({command})" for command in COMMAND_BYTES))


def room_for_samples(text: str, count: int) -> int:
    """How many bytes a song file leaves for so many samples."""
    return ROOM - song_bytes(text) - SAMPLE_ENTRY * count


def song_bytes(text: str) -> int:
    """How much AddmusicK makes of a song file, or up to a fifth more."""
    instruments, commands = text.split("#instruments", 1)[1].split("}", 1)
    commands = re.sub(r";.*", "", commands)
    macros = dict(re.findall(r'"(\w+)\s*=\s*(.*)"', commands))
    commands = re.sub(r'".*"', "", commands)
    words = re.compile("|".join(sorted(macros, key=len, reverse=True)))
    commands = words.sub(lambda word: macros[word[0]], commands)
    costs = list(COMMAND_BYTES.values())
    return (POINTERS + INSTRUMENT * instruments.count(".brr")
            + sum(costs[command.lastindex - 1] for command in COMMAND.finditer(commands)))
