"""Let channels trade a section of the song, as many at once as it takes to leave fewer instruments in them.

A game can hand its parts around: in one section the bass is on the voice that has the melody in the next. Then no
trade between two channels helps before the others are made too. So this tries every section, from any place where an
instrument comes in to any other. What each channel plays there can go to any channel, and the best way to hand it
out is an assignment problem.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from gen2smw.instruments.instrument import SHORT_RING, Instrument, Played, PlayedSounds
from gen2smw.reading import vgm
from gen2smw.reading.song import starts_again
from gen2smw.score.combine import BETWEEN_PHRASES, fades_at

NEAR = 0.5 * vgm.FRAME  # sounds that start together can be this far apart in the log
NEVER = 10 ** 4  # the cost of what isn't possible


class _Possible(NamedTuple):
    """The sections where a trade could help. Each array has a row for each of them."""

    first: np.ndarray  # the time where it starts, by number
    last: np.ndarray  # and where it ends
    costs: np.ndarray  # how many instruments each channel brings to every other that gets it, one after another
    rough: np.ndarray  # how many instruments fewer there could be at most if everything could move


class _Sounds(NamedTuple):
    """One sound for each channel (last index) at some times. All arrays have the same shape."""

    start: np.ndarray
    end: np.ndarray
    fades: np.ndarray  # when you don't hear it anymore if nothing cuts it off
    next: np.ndarray  # when the one after it in its channel starts
    is_dry: np.ndarray  # whether it hardly rings after its end

    def __getitem__(self, index: object) -> _Sounds:
        return _Sounds(*(values[index] for values in (self.start, self.end, self.fades, self.next, self.is_dry)))

    def can_come_before(self, after: np.ndarray) -> np.ndarray:
        """Whether each one still stops when it did before if another one comes next, which starts at `after`."""
        on_same_beat = after - self.start < np.minimum(vgm.FRAME, self.next - self.start)
        stops, stopped = np.minimum(self.fades, after), np.minimum(self.fades, self.next)
        is_only_ringing = np.minimum(stops, stopped) >= self.end - NEAR
        return ~on_same_beat & ((abs(stops - stopped) <= NEAR) | is_only_ringing & self.is_dry)


class _Trade(NamedTuple):
    first: int  # as in the sections
    last: int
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
    """The channels, cut at every time where an instrument comes in.

    In all arrays, the first index is for those times. The last one is the end of the song.
    """

    def __init__(self, played: Played, instruments: list[Instrument], loop: range | None) -> None:
        self.played = played
        self.channels = list(played.values())
        self.times = np.array([*_entries(self.channels), math.inf])
        starts = [np.array([sound.start for sound, _ in sounds] + [math.inf]) for sounds in self.channels]
        self.cuts = np.transpose([np.searchsorted(same[:-1], self.times) for same in starts])  # sounds before each time
        self.uses = self._uses()
        # For each time and instrument, the channels that play it when it comes last before that, and when it comes next
        self.used_last, self.used_next = _last_uses(self.uses), _last_uses(self.uses[:, ::-1])[::-1]
        self.last_sounds = _last_sounds(self.channels, self.cuts, instruments, loop)
        self.next_starts = _picked(starts, self.cuts)  # when the first sound from each time on starts
        # Whether what a channel (row) plays before each time can be followed by what another one (column) plays then
        self.can_follow = self.last_sounds[:, :, None].can_come_before(self.next_starts[:, None])

        self.period = len(loop) if loop else math.inf
        loop_cuts = np.array([np.searchsorted(same, loop.start if loop else 0) for same in starts])
        self.first_again = _picked(starts, loop_cuts[None])[0]  # the start of each channel's first sound in the loop
        self.next_again = _picked(starts, np.maximum(self.cuts, loop_cuts))  # and of the first one from each time on

    def _uses(self) -> np.ndarray:
        """Whether each channel uses each instrument from one time to the next."""
        numbers = sorted({number for sounds in self.channels for _, number in sounds})
        uses = np.zeros((len(self.channels), len(self.times) - 1, len(numbers)), bool)
        for channel, sounds in enumerate(self.channels):
            for piece, (start, end) in enumerate(pairwise(self.cuts[:, channel])):
                uses[channel, piece, [numbers.index(number) for _, number in sounds[start:end]]] = True
        return uses

    def best_trade(self) -> _Trade | None:
        """The trade that leaves the fewest instruments, or None if there's none that helps.

        If several are as good, it's the one that moves the instruments around the least.
        """
        sections = self._sections()
        if not len(sections.first):
            return None
        shape = len(self.channels), len(self.channels)
        different, which = np.unique(sections.costs, axis=0, return_inverse=True)
        different = different.reshape(-1, *shape)
        most = _saved(different, np.maximum(_fewest(different), _fewest(different.transpose(0, 2, 1))))
        best, sources = 1, {}
        for number in np.argsort(-most, kind="stable").tolist():
            if most[number] < best:
                break
            ways, targets = linear_sum_assignment(different[number])
            saved = int(_saved(different[number], different[number][ways, targets].sum()))
            if saved > best:
                best, sources = saved, {}
            if saved == best:
                sources[number] = tuple(np.argsort(targets).tolist())
        found = np.flatnonzero(np.isin(which, [*sources]))
        found = found[np.lexsort((sections.last[found], sections.first[found], -sections.rough[found]))]
        return min((_Trade(int(sections.first[place]), int(sections.last[place]), sources[int(which[place])])
                    for place in found), key=self._moves, default=None)

    def _sections(self) -> _Possible:
        before = np.logical_or.accumulate(self.uses, axis=1)
        after = np.logical_or.accumulate(self.uses[:, ::-1], axis=1)[:, ::-1]
        none = np.zeros_like(self.uses[:, :1])
        before, after = np.concatenate([none, before], axis=1), np.concatenate([after, none], axis=1)
        found = []
        for first in range(len(self.times) - 1):
            inside = np.logical_or.accumulate(self.uses[:, first:], axis=1)
            new = ~(before[:, first:first + 1] | after[:, first + 1:])
            costs = np.einsum("ski,tki->kst", inside.astype(np.int16), new.astype(np.int16))
            rough = _saved(costs, costs.min(axis=2).sum(axis=1))
            sizes = np.flatnonzero(rough > 0)
            lasts = first + sizes + 1
            costs = np.where(self._can_move(first, lasts), costs[sizes], np.int16(NEVER))
            could_help = _saved(costs, _fewest(costs)) > 0
            found.append(_Possible(np.full(could_help.sum(), first), lasts[could_help],
                                   costs[could_help].reshape(-1, len(self.channels) ** 2), rough[sizes][could_help]))
        return _Possible(*map(np.concatenate, zip(*found)))

    def _can_move(self, first: int, lasts: np.ndarray) -> np.ndarray:
        """Whether every sound still stops when it did before, if a section goes from one channel to another.

        The indexes are for where the section ends, for the channel that it comes from, and for the one it goes to.
        That one then has up to three pieces: what it plays before the section, the section, and what it plays later.
        """
        has_before = self.cuts[first] > 0
        has_section = (self.cuts[lasts] > self.cuts[first])[:, :, None]
        has_later = (self.cuts[lasts] < self.cuts[-1])[:, None]
        before, later = self.last_sounds[first], self.next_starts[lasts]
        fits = ~(has_before & has_section) | self.can_follow[first].T
        fits = fits & (~(has_section & has_later) | self.can_follow[lasts])
        fits &= ~(has_before & has_later) | has_section | before.can_come_before(later)[:, None]

        # What comes after the last sound is the channel's first one in the loop, from whichever piece has that.
        in_section = self.next_again[first][:, None]
        again = np.where(in_section < self.times[lasts][:, None, None], in_section, self.next_again[lasts][:, None])
        again = np.where(self.first_again < self.times[first], self.first_again, again) + self.period
        ends_well = np.where(has_later, self.last_sounds[-1].can_come_before(again), np.where(
            has_section, self.last_sounds[lasts][:, :, None].can_come_before(again), before.can_come_before(again)))
        fits &= ~(has_before | has_section | has_later) | ends_well
        return fits | np.eye(len(self.channels), dtype=bool)

    def _moves(self, trade: _Trade) -> int:
        """How many times more than before an instrument goes on in other channels after a trade."""
        sources = list(trade.sources)
        start, end = self.used_last[trade.first], self.used_next[trade.last]
        section_start, section_end = self.used_next[trade.first], self.used_last[trade.last]
        is_inside = self.uses[:, trade.first:trade.last].any(axis=(0, 1))
        before = _changes(start, section_start) + _changes(section_end, end)
        after = _changes(start, section_start[sources]) + _changes(section_end[sources], end)
        return int((after - before)[is_inside].sum())

    def after(self, trade: _Trade) -> Played:
        """The song after a trade."""
        traded = {}
        for name, source, target in zip(self.played, trade.sources, range(len(self.channels))):
            sounds = [*self.channels[target][:self.cuts[trade.first, target]],
                      *self.channels[source][self.cuts[trade.first, source]:self.cuts[trade.last, source]],
                      *self.channels[target][self.cuts[trade.last, target]:]]
            if sounds:
                traded[name] = sounds
        return traded


def _saved(costs: np.ndarray, new: np.ndarray) -> np.ndarray:
    """How many instruments fewer there are if that many are `new` in their channels."""
    return np.trace(costs, axis1=-2, axis2=-1) - new


def _fewest(costs: np.ndarray) -> np.ndarray:
    """At least so many new instruments come with any way to hand out each section."""
    rows = costs.min(axis=2)
    return rows.sum(axis=1) + (costs - rows[:, :, None]).min(axis=1).sum(axis=1)


def _last_uses(uses: np.ndarray) -> np.ndarray:
    """For each time and one more, which channels (rows) played each instrument when it came last before that."""
    last = [np.zeros_like(uses[:, 0])]
    for now in uses.transpose(1, 0, 2):
        last.append(np.where(now.any(axis=0), now, last[-1]))
    return np.array(last)


def _changes(channels: np.ndarray, others: np.ndarray) -> np.ndarray:
    """1 for each instrument that some channels play and others then go on with, or 0 if they're the same or none."""
    return ((channels != others).any(axis=0) & channels.any(axis=0) & others.any(axis=0)).astype(int)


def _last_sounds(channels: list[PlayedSounds], cuts: np.ndarray, instruments: list[Instrument],
                 loop: range | None) -> _Sounds:
    """The last sound of each channel before each time. If there's none yet, it's the first."""
    properties = []
    for sounds in channels:
        starts = [sound.start for sound, _ in sounds]
        properties.append([starts, [sound.end for sound, _ in sounds],
                           [fades_at(sound, instruments[number]) for sound, number in sounds],
                           [*starts[1:], starts_again(starts, loop)],
                           [instruments[number].ring <= SHORT_RING for _, number in sounds]])
    return _Sounds(*(_picked([np.array(values) for values in same], np.maximum(cuts - 1, 0))
                     for same in zip(*properties)))


def _picked(channels: list[np.ndarray], places: np.ndarray) -> np.ndarray:
    """One value of each channel at each time. `places` has a row for each time, and says which ones."""
    return np.transpose([values[same] for values, same in zip(channels, places.T)])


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
