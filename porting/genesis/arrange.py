"""Keep each instrument in one channel.

The game plays a part on whichever voice is free, so a bass line can move to another voice halfway
through the song, and a melody can go between the hits of a drum. Two voices that are both silent for a
moment can trade places from there on. The SNES has two more channels than the Genesis has voices, so a
melody can also leave a drum's channel, one note at a time.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from porting.genesis import vgm
from porting.genesis.chip import RATE
from porting.genesis.drums import Hit
from porting.genesis.instruments import Instrument, Played
from porting.genesis.notes import midi
from porting.genesis.performance import Performance

CHANNELS = 8
WORTH = 10  # changes between drums and melody that a new channel has to save
DRUM = 2  # pitches; what plays more is a melody

Trade = tuple[int, int, int]  # when, and between which voices


def arrange(performance: Performance, played: Played, instruments: list[Instrument]) -> tuple[Performance, Played]:
    """Let voices trade places for as long as that leaves fewer instruments per voice, and drums on their own."""
    trades, end = list(performance.trades), round(performance.seconds * vgm.RATE)
    while True:
        able = [(_changes(played) - _changes(new), -time, (time, one, other), new)
                for one in played for other in played if one < other
                for time in _pauses(played[one], played[other], instruments, end)
                for new in [_trade(played, time, one, other)]]
        saved, _, trade, new = max(able, key=lambda option: option[:2], default=(0, 0, None, played))
        if saved <= 0:
            break
        played = new
        trades.append(trade)
    while moves := _best_move(played, instruments, end):
        for move in moves:
            played = _trade(played, *move)
        trades += moves
    voices = {voice: [sound for sound, _ in sounds] for voice, sounds in played.items()}
    return replace(performance, voices=voices, trades=tuple(trades)), played


def _best_move(played: Played, instruments: list[Instrument], end: int) -> list[Trade]:
    """The trades that take a melody out of a drum's channel, if that's worth it."""
    pitches: dict[int, set[int]] = {}
    for sound, number in (pair for sounds in played.values() for pair in sounds):
        pitches.setdefault(number, set()).add(0 if isinstance(sound, Hit) else round(midi(sound.hz)))
    melodies = {number for number, used in pitches.items() if len(used) > DRUM}

    def mixed(sounds: list) -> int:
        kinds = [number in melodies for _, number in sounds]
        return sum(one != after for one, after in zip(kinds, kinds[1:]))

    melodic = {voice: sounds for voice, sounds in played.items() if melodies.issuperset(i for _, i in sounds)}
    if len(played) < CHANNELS:
        melodic[max(played) + 1] = []
    best, moves = 0, []
    for voice in played.keys() - melodic.keys():
        sounds = played[voice]
        for number in {number for _, number in sounds} & melodies:
            saved = mixed(sounds) - mixed([pair for pair in sounds if pair[1] != number])
            for other, there in melodic.items():
                gain = saved - WORTH * (not there)
                if gain > best and (times := _moves(sounds, there, number, instruments, end)):
                    best, moves = gain, [(time, voice, other) for time in times]
    return moves


def _moves(sounds: list, there: list, number: int, instruments: list[Instrument], end: int) -> list[int]:
    """When to trade, there and back, to move an instrument's notes to where some other sounds are, if they fit."""
    def silent(pair: tuple) -> int:
        return pair[0].end + round(instruments[pair[1]].ring * vgm.RATE)

    busy = [(sound.start + turn, silent((sound, i)) + turn) for turn in (-end, 0, end) for sound, i in there]
    times = []
    for pair, after in zip(sounds, [*(sound.start for sound, _ in sounds[1:]), end]):
        if pair[1] == number:
            begin, stop = pair[0].start, min(silent(pair), after)
            if any(start < stop and begin < until for start, until in busy):
                return []
            times += [begin, min([after, *(start for start, _ in busy if start >= stop)])]
    return times


def follow(performance: Performance, waves: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """The sound of each voice of the original, with the same trades."""
    silence = np.zeros_like(next(iter(waves.values())))
    waves = {voice: waves.get(voice, silence) for voice in performance.voices}
    for time, one, other in performance.trades:
        at, (a, b) = round(time / vgm.RATE * RATE), (waves[one], waves[other])
        waves = waves | {one: np.concatenate([a[:at], b[at:]]), other: np.concatenate([b[:at], a[at:]])}
    return waves


def _changes(played: Played) -> int:
    """How many instruments all voices use together."""
    return sum(len({number for _, number in sounds}) for sounds in played.values())


def _pauses(one: list, other: list, instruments: list[Instrument], end: int) -> list[int]:
    """The starts of sounds before which both voices are silent, if they also are when the song ends."""
    both = sorted((sound.start, sound.end + instruments[number].ring * vgm.RATE) for sound, number in (*one, *other))
    first, last = both[0][0] + end, max(silent for _, silent in both)
    if last > first:
        return []
    pauses, silent = [], both[0][1]
    for start, until in both[1:]:
        if start >= silent:
            pauses.append(start)
        silent = max(silent, until)
    return pauses


def _trade(played: Played, time: int, one: int, other: int) -> Played:
    before = {voice: [s for s in played.get(voice, []) if s[0].start < time] for voice in (one, other)}
    after = {voice: [s for s in played.get(voice, []) if s[0].start >= time] for voice in (one, other)}
    return played | {one: before[one] + after[other], other: before[other] + after[one]}
