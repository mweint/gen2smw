"""Turn the Genesis's voices into SNES channels, and keep each instrument in one of them.

The game plays a part on whichever voice is free, so a bass line can move to another voice halfway
through the song, and a melody can go between the hits of a drum. Every voice starts out as a channel.
Two channels that are both silent for a moment can trade places from there on. The SNES has two more
channels than the Genesis has voices, so a melody can also leave the channel of a drum, one note at a time.

Sound effects cut into the last two channels, so a song that needs those plays its quietest parts there.
"""

from __future__ import annotations

import bisect
import itertools
from typing import NamedTuple

from gen2smw.instruments.instrument import Instrument, Played, PlayedSounds
from gen2smw.reading import vgm
from gen2smw.reading.drums import Hit
from gen2smw.reading.fm_notes import midi
from gen2smw.reading.song import Sound

CHANNELS = 8
EFFECT_CHANNELS = 2  # the last ones, which jumps, coins and other sound effects take over
NEW_CHANNEL_COST = 10  # changes to or from a melody that a new channel has to save
MELODY_PITCHES = 3  # an instrument that plays fewer, like a drum, isn't a melody


class _Trade(NamedTuple):
    """Two channels trade places from some time on."""

    time: int
    one: int
    other: int


class _Move(NamedTuple):
    """Move a melody to another channel."""

    instrument: int
    source: int
    target: int
    saved: int  # changes to or from a melody, less the cost of a new channel


def arrange(played: Played, instruments: list[Instrument], seconds: float) -> Played:
    """What each SNES channel plays: as few instruments as possible, and melodies apart from the rest.

    The channels come out in order.
    """
    end = round(seconds * vgm.RATE)
    played = _collect_instruments(played, instruments, end)
    while trades := _trades_that_move_a_melody(played, instruments, end):
        for trade in trades:
            played = _traded(played, trade)
    return _quietest_last(played, instruments)


def _quietest_last(played: Played, instruments: list[Instrument]) -> Played:
    """Put the quietest channels where sound effects cut in, with the very quietest last."""
    safe = CHANNELS - EFFECT_CHANNELS
    by_power = sorted(played, key=lambda channel: _average_power(played[channel], instruments), reverse=True)
    order = sorted(by_power[:safe], key=list(played).index) + by_power[safe:]
    return {channel: played[channel] for channel in order}


def _average_power(sounds: PlayedSounds, instruments: list[Instrument]) -> float:
    """How loud a channel is while it plays."""
    lengths = [sound.end - sound.start for sound, _ in sounds]
    powers = [instruments[number].sample.power for _, number in sounds]
    return sum(power * length for power, length in zip(powers, lengths)) / sum(lengths)


def _collect_instruments(played: Played, instruments: list[Instrument], end: int) -> Played:
    """Make the trade that leaves the fewest instruments per channel, for as long as that helps."""
    while trades := _possible_trades(played, instruments, end):
        best = min((_traded(played, trade) for trade in trades), key=_instrument_count)
        if _instrument_count(best) >= _instrument_count(played):
            break
        played = best
    return played


def _instrument_count(played: Played) -> int:
    """How many instruments each channel uses, added up over all channels."""
    return sum(len(_instruments_in(sounds)) for sounds in played.values())


def _possible_trades(played: Played, instruments: list[Instrument], end: int) -> list[_Trade]:
    """Every trade between two channels while both are silent, from early to late."""
    trades = [_Trade(time, one, other) for one, other in itertools.combinations(played, 2)
              for time in _pauses([*played[one], *played[other]], instruments, end)]
    return sorted(trades, key=lambda trade: trade.time)


def _pauses(sounds: PlayedSounds, instruments: list[Instrument], end: int) -> list[int]:
    """The starts of sounds that no other still rings into. There are none if the song's end rings into its start."""
    spans = sorted((sound.start, _silent_from(sound, instruments[number])) for sound, number in sounds)
    first_start, silent = spans[0]
    if max(until for _, until in spans) > first_start + end:
        return []
    pauses = []
    for start, until in spans[1:]:
        if start >= silent:
            pauses.append(start)
        silent = max(silent, until)
    return pauses


def _trades_that_move_a_melody(played: Played, instruments: list[Instrument], end: int) -> list[_Trade]:
    """The trades that take a melody out of a channel that also plays something else, if that's worth it."""
    for move in sorted(_possible_moves(played), key=lambda move: move.saved, reverse=True):
        times = _trade_times(played[move.source], played.get(move.target, []), move.instrument, instruments, end)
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


def _trade_times(sounds: PlayedSounds, others: PlayedSounds, number: int, instruments: list[Instrument],
                 end: int) -> list[int]:
    """When to trade, there and back, to move an instrument's notes in between some other sounds, if they fit."""
    # Sounds at the end of the song can still ring at its start, and the other way around.
    busy = [(sound.start + turn, _silent_from(sound, instruments[other]) + turn)
            for turn in (-end, 0, end) for sound, other in others]
    times = []
    for (sound, other), after in zip(sounds, [*(sound.start for sound, _ in sounds[1:]), end]):
        if other == number:
            stop = min(_silent_from(sound, instruments[number]), after)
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


def _first_from(time: int, sounds: PlayedSounds) -> int:
    """The index of the first sound that starts at some time or later."""
    return bisect.bisect_left(sounds, time, key=lambda pair: pair[0].start)


def _instruments_in(sounds: PlayedSounds) -> set[int]:
    """The instruments that play some sounds."""
    return {number for _, number in sounds}


def _silent_from(sound: Sound, instrument: Instrument) -> int:
    """When a sound has stopped ringing."""
    return sound.end + round(instrument.ring * vgm.RATE)
