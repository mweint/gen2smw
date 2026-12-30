"""Let channels trade a section of the song, as many at once as it takes to leave fewer instruments in them.

A game can hand its parts around: in one section the bass is on the voice that has the melody in the next. Then no
trade between two channels helps before the others are made too. So this tries every section, from any place where an
instrument comes in to any other. What each channel plays there can go to any channel, and the best way to hand it
out is an assignment problem.
"""

from __future__ import annotations

import bisect
from collections.abc import Iterator
from itertools import pairwise
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from gen2smw.instruments.instrument import SHORT_RING, Instrument, Played, PlayedSounds
from gen2smw.reading import vgm
from gen2smw.reading.song import starts_again
from gen2smw.score.combine import BETWEEN_PHRASES, fades_at

NEAR = 0.5 * vgm.FRAME  # sounds that start together can be this far apart in the log
NEVER = 10 ** 6  # the cost of what isn't possible


class _Trade(NamedTuple):
    first: int  # the time where the section starts, by number
    last: int  # and where it ends
    sources: tuple[int, ...]  # for each channel, which one it gets the section from


def trade_sections(played: Played, instruments: list[Instrument], loop: range | None) -> Played:
    """Make the trade that leaves the fewest instruments per channel, for as long as that helps.

    A channel that has nothing left to play is gone.
    """
    song = _Sections(played, instruments, loop)
    while trade := song.best_trade():
        song = _Sections(song.after(trade), instruments, loop)
    return song.played


class _Sections:
    """The channels, cut at every time where an instrument comes in."""

    def __init__(self, played: Played, instruments: list[Instrument], loop: range | None) -> None:
        self.played = played
        self.instruments = instruments
        self.channels = list(played.values())
        self.loop = loop
        self.starts = [[sound.start for sound, _ in sounds] for sounds in self.channels]
        self.fades = [[fades_at(sound, instruments[number]) for sound, number in sounds]
                      for sounds in self.channels]
        self.nexts = [[*starts[1:], starts_again(starts, loop)] for starts in self.starts]
        self.times = _entries(self.channels)
        self.cuts = [[bisect.bisect_left(starts, time) for time in self.times] + [len(starts)]
                     for starts in self.starts]
        self.uses = self._uses()

    def _uses(self) -> np.ndarray:
        """Whether each channel uses each instrument from one time to the next."""
        numbers = sorted({number for sounds in self.channels for _, number in sounds})
        uses = np.zeros((len(self.channels), len(self.times), len(numbers)), bool)
        for channel, sounds in enumerate(self.channels):
            for piece, (start, end) in enumerate(pairwise(self.cuts[channel])):
                uses[channel, piece, [numbers.index(number) for _, number in sounds[start:end]]] = True
        return uses

    def best_trade(self) -> _Trade | None:
        """The trade that leaves the fewest instruments, or None if there's none that helps.

        If several are as good, it's the one that moves the instruments around the least.
        """
        best, trades = 1, []
        for first, last, most, costs in sorted(self._sections(), key=lambda section: section[2], reverse=True):
            if most < best:
                break
            saved, sources = self._assign(first, last, costs)
            if saved > best:
                best, trades = saved, []
            if saved == best:
                trades.append(_Trade(first, last, sources))
        return min(trades, key=self._moves, default=None)

    def _sections(self) -> Iterator[tuple[int, int, int, np.ndarray]]:
        """Every section where a trade could help, and how many instruments fewer there could be at most.

        The last part is how many new ones each channel (row) would bring to every other (column).
        """
        before = np.logical_or.accumulate(self.uses, axis=1)
        after = np.logical_or.accumulate(self.uses[:, ::-1], axis=1)[:, ::-1]
        none = np.zeros_like(self.uses[:, :1])
        before, after = np.concatenate([none, before], axis=1), np.concatenate([after, none], axis=1)
        for first in range(len(self.times)):
            inside = np.logical_or.accumulate(self.uses[:, first:], axis=1)
            new = ~(before[:, first:first + 1] | after[:, first + 1:])
            costs = np.einsum("ski,tki->kst", inside.astype(np.int32), new.astype(np.int32))
            most = np.trace(costs, axis1=1, axis2=2) - costs.min(axis=2).sum(axis=1)
            for size in np.flatnonzero(most > 0).tolist():
                yield first, first + size + 1, int(most[size]), costs[size]

    def _assign(self, first: int, last: int, costs: np.ndarray) -> tuple[int, tuple[int, ...]]:
        """The best way to hand out a section: how many instruments fewer there are, and what each channel gets."""
        now = np.trace(costs)
        while True:
            sources, targets = linear_sum_assignment(costs)
            wrong = [pair for pair in zip(sources, targets) if not self._can_move(*pair, first, last)]
            if not wrong:
                return int(now - costs[sources, targets].sum()), tuple(np.argsort(targets).tolist())
            costs[tuple(zip(*wrong))] = NEVER

    def _can_move(self, source: int, target: int, first: int, last: int) -> bool:
        """Whether every sound still stops when it did before, if a section goes from one channel to another."""
        pieces = [(target, 0, self.cuts[target][first]),
                  (source, self.cuts[source][first], self.cuts[source][last]),
                  (target, self.cuts[target][last], len(self.starts[target]))]
        pieces = [(channel, start, end) for channel, start, end in pieces if start < end]
        if source == target or not pieces:
            return True
        seams = [(channel, end - 1, self.starts[after][start])
                 for (channel, _, end), (after, start, _) in pairwise(pieces)]
        channel, _, end = pieces[-1]
        seams.append((channel, end - 1, self._starts_again(pieces)))
        return all(self._stops_the_same(*seam) for seam in seams)

    def _stops_the_same(self, channel: int, place: int, after: float) -> bool:
        """Whether a sound still stops when it did before if another one comes next, which starts at `after`."""
        sound, number = self.channels[channel][place]
        if after - sound.start < min(vgm.FRAME, self.nexts[channel][place] - sound.start):
            return False  # they'd be on the same beat
        fades = self.fades[channel][place]
        stops, stopped = min(fades, after), min(fades, self.nexts[channel][place])
        is_only_ringing = min(stops, stopped) >= sound.end - NEAR
        return abs(stops - stopped) <= NEAR or is_only_ringing and self.instruments[number].ring <= SHORT_RING

    def _starts_again(self, pieces: list[tuple[int, int, int]]) -> float:
        """When the first sound of a channel that is made of these comes again."""
        looped = self.loop.start if self.loop else 0
        firsts = [self.starts[channel][max(start, bisect.bisect_left(self.starts[channel], looped)):end][:1]
                  for channel, start, end in pieces]
        return starts_again([start for first in firsts for start in first], self.loop)

    def _moves(self, trade: _Trade) -> int:
        """How often an instrument goes on in other channels than before, after a trade."""
        uses = self.uses.copy()
        uses[:, trade.first:trade.last] = uses[trade.sources, trade.first:trade.last]
        moves = 0
        for channels in uses.transpose(2, 1, 0):
            where = channels[channels.any(axis=1)]
            moves += int((where[1:] != where[:-1]).any(axis=1).sum())
        return moves

    def after(self, trade: _Trade) -> Played:
        """The song after a trade."""
        traded = {}
        for name, source, target in zip(self.played, trade.sources, range(len(self.channels))):
            sounds = [*self.channels[target][:self.cuts[target][trade.first]],
                      *self.channels[source][self.cuts[source][trade.first]:self.cuts[source][trade.last]],
                      *self.channels[target][self.cuts[target][trade.last]:]]
            if sounds:
                traded[name] = sounds
        return traded


def _entries(channels: list[PlayedSounds]) -> list[float]:
    """When any instrument comes in, or comes back after a rest, just before all sounds that start there."""
    entries = set()
    for sounds in channels:
        ends: dict[int, int] = {}
        for sound, number in sounds:
            if number not in ends or sound.start - ends[number] > BETWEEN_PHRASES:
                entries.add(sound.start - NEAR)
            ends[number] = sound.end
    times: list[float] = []
    for entry in sorted(entries):
        if not times or entry - times[-1] > NEAR:
            times.append(entry)
    return times
