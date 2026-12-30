"""Work out how long AddmusicK's driver is busy on each tick, from what is written in the channels."""

from __future__ import annotations

import re
from collections.abc import Iterator

import numpy as np

from gen2smw.song_file.codes import AT_KEY_ON, NO_KEY_ON, NONE
from gen2smw.song_file.size import LENGTH, ticks_of

# All in milliseconds, as measured in the driver
EACH_TICK, CHANNEL = 0.8, 0.35  # whatever is played
NOTE = 0.9
RUN_CODE = 0.15  # whatever is in it
COMMANDS = {"@": 0.7, "v": 0.15, "y": 0.15, "(!": 0.25, "]": 0.25, "(": 0.4, "$DD": 0.3, "$DE": 0.2, "$DF": 0.1,
            "$E5": 0.2, "$E8": 0.4, "$ED": 0.9, "$EE": 0.15, "$F4": 0.9, "$FA": 0.2, "$FD": 0.1}  # by how they start
GOES_ON = {"$DE": 0.4, "$E5": 0.4}  # what a vibrato and a tremolo take on every tick
STOPS = {"$DF": "$DE", "$FD": "$E5"}
PIECE = re.compile("|".join([
    r"(?P<starts>\[\[|(?:\((?P<label>\d+)\))?\[)", r"(?P<ends>\]\]?)(?P<times>\d*)",
    r"\((?P<phrase>\d+)\)(?P<phrase_times>\d*)", "(?P<loop>/)", f"l(?P<default>{LENGTH})", "q..",
    r"(?P<command>\$DD\$..\$..\s*(?:o\d|[<>])*[a-g][+-]?|(?:\$..)+|[@vy]\d+|\(!(?P<code>\d+),(?P<when>-?\d+)[^)]*\))",
    rf"(?P<note>[a-gr^])[+-]?(?P<length>{LENGTH})"]))
Pieces = list[re.Match[str]]


def busy_times(channels: list[str], codes: dict[str, str]) -> list[tuple[np.ndarray, int]]:
    """How many ms each tick of every channel takes, and the tick where its loop starts.

    `codes` are the commands that AddmusicK runs by itself, by their number.
    """
    return [_channel_times(pieces, codes) for pieces in _as_played(channels)]


def _as_played(channels: list[str]) -> Iterator[Pieces]:
    """The commands and notes of every channel, with its loops and phrases as often as they're played."""
    phrases: dict[str, Pieces] = {}
    for channel in channels:
        levels: list[Pieces] = [[]]
        labels: list[str | None] = []
        for piece in PIECE.finditer(channel):
            if piece["starts"]:
                levels.append([])
                labels.append(piece["label"])
            elif piece["ends"]:
                body, label = [*levels.pop(), piece], labels.pop()
                levels[-1] += body * int(piece["times"] or 1)
                if label:
                    phrases[label] = body
            elif piece["phrase"]:
                levels[-1] += [piece, *phrases[piece["phrase"]] * int(piece["phrase_times"] or 1)]
            else:
                levels[-1].append(piece)
        yield levels[0]


def _channel_times(pieces: Pieces, codes: dict[str, str]) -> tuple[np.ndarray, int]:
    times: list[float] = []  # by tick
    loop = default = 0
    before = at_key_on = 0.0  # what the commands before a note take, and the code that runs with it
    going_on: dict[str, float] = {}
    is_rest = False
    for piece in pieces:
        if piece["loop"]:
            loop = len(times)
        elif piece["default"]:
            default = ticks_of(piece["default"], default)
        elif piece["note"]:
            if piece["note"] != "^":
                is_rest = piece["note"] == "r"
                before += 0 if is_rest else NOTE + at_key_on
            each = 0.0 if is_rest else sum(going_on.values())
            times += [before + each, *[each] * (ticks_of(piece["length"], default) - 1)]
            before = 0.0
        else:
            before += _time_of(piece[0])
            going_on |= {start: time for start, time in GOES_ON.items() if piece[0].startswith(start)}
            going_on.pop(STOPS.get(piece[0], ""), None)
            if piece["when"] == str(AT_KEY_ON):
                at_key_on = RUN_CODE + sum(map(_time_of, codes[piece["code"]].split()))
            elif piece["when"] in (str(NO_KEY_ON), str(NONE)):
                at_key_on = 0.0
    return np.array(times), loop


def _time_of(command: str) -> float:
    return next((time for start, time in COMMANDS.items() if command.startswith(start)), 0.0)
