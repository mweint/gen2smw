"""Which bars are the same music, and one way to play each of their notes."""

from collections import defaultdict
from itertools import groupby

from .beat import Beat
from .channels import Play
from .instruments.record import Bank


def places(channels: list[list[Play]], beat: Beat, bank: Bank) -> list[list[Play]]:
    """All times that each note of a bar is played. Bars are the same with the same notes at the same places."""
    def note(play):
        tuning = bank.instruments[play.instrument].tuning
        return play.start % beat.bar, play.instrument, round(tuning.pitch(play.part.pitches[0][1]))

    found = defaultdict(list)
    for line in channels:
        for _, bar in groupby(line, key=lambda play: play.start // beat.bar):
            bar = list(bar)
            music = tuple(map(note, bar))
            for i, play in enumerate(bar):
                found[music, i].append(play)
    return list(found.values())


def alike(times: list[Play], ways, fits, plain) -> dict:
    """One way for as many of these times as it fits, and the plainest of those. Then another for what's left.

    A way has to fit what the game plays each time. What doesn't is a difference that is heard.
    """
    fitting = {way: {play for play in times if fits(play, way)} for way in ways}
    chosen, left = {}, set(times)
    while left:
        best = max(fitting, key=lambda way: (len(fitting[way] & left), plain(way)))
        chosen |= dict.fromkeys(fitting[best] & left, best)
        left -= fitting[best]
    return chosen
