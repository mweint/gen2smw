"""Turn the Genesis's voices into SNES channels, and keep each instrument in one of them.

The game plays a part on whichever voice is free, so a bass line can move to another voice halfway
through the song, and a melody can go between the hits of a drum. Every voice starts out as a channel, or
shares one if there are more than the SNES has. Two channels that are both silent for a moment can trade
places from there on. If the song leaves a channel free, a melody can also leave the channel of a drum, one
note at a time.

Sound effects cut into the last two channels, so a song that needs those plays its quietest parts there.
"""

from __future__ import annotations

import bisect
import itertools
import operator
from dataclasses import replace
from typing import NamedTuple

from gen2smw.instruments.instrument import Instrument, Played, PlayedSounds
from gen2smw.reading.drums import Hit
from gen2smw.reading.fm_notes import midi
from gen2smw.reading.song import Song, starts_again
from gen2smw.score.combine import CHANNELS, combine_voices
from gen2smw.score.crossings import SCRAMBLED, undo_crossings
from gen2smw.score.sections import trade_sections
from gen2smw.score.sort_notes import sort_notes

EFFECT_CHANNELS = 2  # the last ones, which jumps, coins and other sound effects take over
NEW_CHANNEL_COST = 10  # changes to or from a melody that a new channel has to save
MELODY_PITCHES = 3  # an instrument that plays fewer, like a drum, isn't a melody


class _Trade(NamedTuple):
    """Two channels trade places from some time on."""

    time: float
    one: int
    other: int


class _Move(NamedTuple):
    """Move a melody to another channel."""

    instrument: int
    source: int
    target: int
    saved: int  # changes to or from a melody, less the cost of a new channel


def arrange(played: Played, instruments: list[Instrument], song: Song) -> Played:
    """What each SNES channel plays: as few instruments as possible, and melodies apart from the rest.

    Instruments that only differ in their vibrato count as one.
    """
    loop = song.loop_steps
    steady = [replace(instrument, vibrato=None) for instrument in instruments]
    shared = [steady.index(instrument) for instrument in steady]
    number_of = {(sound, shared[number]): number for sounds in played.values() for sound, number in sounds}
    played = {voice: [(sound, shared[number]) for sound, number in sounds] for voice, sounds in played.items()}
    channels = _keep_together(played, instruments, loop)
    if _melody_changes(channels) > SCRAMBLED * sum(map(len, played.values())):
        by_note = sort_notes(played, instruments, loop)
        by_note = by_note and _keep_together(by_note, instruments, loop)
        if by_note and _is_tidier(by_note, channels):
            channels = by_note
    channels = undo_crossings(channels, loop)
    return {channel: [(sound, number_of[sound, number]) for sound, number in sounds]
            for channel, sounds in _quietest_last(channels, instruments).items()}


def _keep_together(played: Played, instruments: list[Instrument], loop: range | None) -> Played:
    """Let channels trade places until each instrument is in as few of them as possible."""
    played = combine_voices(_collect_instruments(played, instruments, loop), instruments, loop)
    played = trade_sections(played, instruments, loop)
    while trades := _trades_that_move_a_melody(played, instruments, loop):
        for trade in trades:
            played = _traded(played, trade)
    return played


def _quietest_last(played: Played, instruments: list[Instrument]) -> Played:
    """Put the quietest channels where sound effects cut in, with the very quietest last."""
    safe = CHANNELS - EFFECT_CHANNELS
    by_power = sorted(played, key=lambda channel: _average_power(played[channel], instruments), reverse=True)
    order = sorted(by_power[:safe], key=list(played).index) + by_power[safe:]
    return dict(enumerate(played[channel] for channel in order))


def _average_power(sounds: PlayedSounds, instruments: list[Instrument]) -> float:
    """How loud a channel is while it plays."""
    lengths = [sound.end - sound.start for sound, _ in sounds]
    powers = [instruments[number].power for _, number in sounds]
    return sum(power * length for power, length in zip(powers, lengths)) / sum(lengths)


def _collect_instruments(played: Played, instruments: list[Instrument], loop: range | None) -> Played:
    """Make the trade that leaves the fewest instruments per channel, for as long as that helps.

    A channel that has nothing left to play is gone.
    """
    while trades := _possible_trades(played, instruments, loop):
        used = {channel: _Used(sounds) for channel, sounds in played.items()}
        best = min(trades, key=lambda trade: _instruments_more(trade, used))
        if _instruments_more(best, used) >= 0:
            break
        played = {channel: sounds for channel, sounds in _traded(played, best).items() if sounds}
    return played


class _Used:
    """The instruments that a channel uses before each of its sounds, and from there on. Each one is a bit."""

    def __init__(self, sounds: PlayedSounds) -> None:
        bits = [1 << number for _, number in sounds]
        self.starts = [sound.start for sound, _ in sounds]
        self.before = [*itertools.accumulate(bits, operator.or_, initial=0)]
        self.after = [*itertools.accumulate(reversed(bits), operator.or_, initial=0)][::-1]

    def around(self, time: float) -> tuple[int, int]:
        """The ones before some time, and those after it."""
        place = bisect.bisect_left(self.starts, time)
        return self.before[place], self.after[place]


def _instruments_more(trade: _Trade, used: dict[int, _Used]) -> int:
    """How many instruments more its two channels use after a trade."""
    before, after = used[trade.one].around(trade.time)
    other_before, other_after = used[trade.other].around(trade.time)
    traded = (before | other_after).bit_count() + (other_before | after).bit_count()
    return traded - (before | after).bit_count() - (other_before | other_after).bit_count()


def _instrument_count(played: Played) -> int:
    """How many instruments each channel uses, added up over all channels."""
    return sum(len(_instruments_in(sounds)) for sounds in played.values())


def _possible_trades(played: Played, instruments: list[Instrument], loop: range | None) -> list[_Trade]:
    """Every trade between two channels while both are silent, from early to late."""
    trades = [_Trade(time, one, other) for one, other in itertools.combinations(played, 2)
              for time in _pauses([*played[one], *played[other]], instruments, loop)]
    return sorted(trades, key=lambda trade: trade.time)


def _pauses(sounds: PlayedSounds, instruments: list[Instrument], loop: range | None) -> list[int]:
    """The starts of sounds that no other still rings into. The loop has none if its end rings into its start."""
    spans = sorted((sound.start, instruments[number].silent_from(sound)) for sound, number in sounds)
    pauses, silent = [], spans[0][1]
    for start, until in spans[1:]:
        if start >= silent:
            pauses.append(start)
        silent = max(silent, until)
    if silent > starts_again((start for start, _ in spans), loop):
        return [pause for pause in pauses if pause < loop.start]
    return pauses


def _trades_that_move_a_melody(played: Played, instruments: list[Instrument], loop: range | None) -> list[_Trade]:
    """The trades that take a melody out of a channel that also plays something else, if that's worth it."""
    for move in sorted(_possible_moves(played), key=lambda move: move.saved, reverse=True):
        times = _trade_times(played[move.source], played.get(move.target, []), move.instrument, instruments, loop)
        if times:
            return [_Trade(time, move.source, move.target) for time in times]
    return []


def _possible_moves(played: Played) -> list[_Move]:
    """Every melody in a channel that also plays something else, with every melodic channel worth moving it to."""
    melodies = _melodies(played)
    melodic = {channel: sounds for channel, sounds in played.items() if _instruments_in(sounds) <= melodies}
    if len(played) < CHANNELS:
        melodic[max(played) + 1] = []
    moves = []
    for source in played.keys() - melodic.keys():
        for number in _instruments_in(played[source]) & melodies:
            others = [(sound, other) for sound, other in played[source] if other != number]
            saved = _changes(played[source], melodies) - _changes(others, melodies)
            for target, sounds in melodic.items():
                cost = 0 if sounds else NEW_CHANNEL_COST
                moves.append(_Move(number, source, target, saved - cost))
    return [move for move in moves if move.saved > 0]


def _melodies(played: Played) -> set[int]:
    """The instruments that play enough pitches to be a melody."""
    pitches: dict[int, set[int]] = {}
    for sound, number in itertools.chain(*played.values()):
        pitches.setdefault(number, set()).add(0 if isinstance(sound, Hit) else round(midi(sound.hz)))
    return {number for number, used in pitches.items() if len(used) >= MELODY_PITCHES}


def _changes(sounds: PlayedSounds, melodies: set[int]) -> int:
    """How often a channel changes between a melody and something else."""
    is_melody = [number in melodies for _, number in sounds]
    return sum(before != after for before, after in itertools.pairwise(is_melody))


def _is_tidier(played: Played, other: Played) -> bool:
    """Whether channels have fewer instruments each, and change them less than half as often."""
    has_fewer = _instrument_count(played) / len(played) < _instrument_count(other) / len(other)
    return has_fewer and _melody_changes(played) < _melody_changes(other) / 2


def _melody_changes(played: Played) -> int:
    """How often channels change from a melody or to one, all together."""
    melodies = _melodies(played)
    return sum(before != after and not melodies.isdisjoint((before, after))
               for sounds in played.values() for (_, before), (_, after) in itertools.pairwise(sounds))


def _trade_times(sounds: PlayedSounds, others: PlayedSounds, number: int, instruments: list[Instrument],
                 loop: range | None) -> list[float]:
    """When to trade, there and back, to move an instrument's notes in between some other sounds, if they fit."""
    busy = [(sound.start, instruments[other].silent_from(sound)) for sound, other in others]
    if loop:
        # Sounds at the end of the loop can still ring at its start, and the other way around.
        looped = [(start, until) for start, until in busy if start >= loop.start]
        busy += [(start + len(loop), until + len(loop)) for start, until in looped]
        busy += [(max(start - len(loop), loop.start), until - len(loop)) for start, until in looped]
    starts = [sound.start for sound, _ in sounds]
    first_again = next((other for sound, other in sounds if loop and sound.start >= loop.start), None)
    followed_by = [*(other for _, other in sounds[1:]), first_again]
    times: list[float] = []
    for (sound, other), after, next_one in zip(sounds, [*starts[1:], starts_again(starts, loop)], followed_by):
        stop = instruments[other].silent_from(sound)
        if number in (other, next_one) and stop > after and instruments[other].release:
            return []  # only its voice's next sound can cut it off
        if other == number:
            stop = min(stop, after)
            if any(start < stop and sound.start < until for start, until in busy):
                return []
            back = min([after, *(start for start, _ in busy if start >= stop)])
            times += [sound.start, back]
    return times


def _traded(played: Played, trade: _Trade) -> Played:
    """The song after a trade."""
    one, other = played.get(trade.one, []), played.get(trade.other, [])
    one_cut, other_cut = _first_from(trade.time, one), _first_from(trade.time, other)
    return played | {trade.one: one[:one_cut] + other[other_cut:], trade.other: other[:other_cut] + one[one_cut:]}


def _first_from(time: float, sounds: PlayedSounds) -> int:
    """The index of the first sound that starts at some time or later."""
    return bisect.bisect_left(sounds, time, key=lambda pair: pair[0].start)


def _instruments_in(sounds: PlayedSounds) -> set[int]:
    """The instruments that play some sounds."""
    return {number for _, number in sounds}
