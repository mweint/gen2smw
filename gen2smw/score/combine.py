"""Fit the Genesis's ten voices into the SNES's eight channels.

Voices that are never heard at the same time can share a channel. Whatever moves is kept as whole as possible: all
notes of an instrument if they fit, or else a phrase, and only if that isn't enough single notes.
"""

from __future__ import annotations

import bisect
import math
from itertools import chain, pairwise
from typing import NamedTuple

from gen2smw.instruments.instrument import Instrument, Played, PlayedSounds
from gen2smw.instruments.tuning import hit_pitch
from gen2smw.reading import vgm
from gen2smw.reading.drums import Hit
from gen2smw.reading.fm_notes import midi
from gen2smw.reading.song import Sound, starts_again

CHANNELS = 8
BETWEEN_PHRASES = 0.5 * vgm.RATE  # how long an instrument is silent, at least


class _Heard(NamedTuple):
    """A sound with its instrument number, and when you don't hear it anymore."""

    start: int
    until: int
    number: int
    sound: Sound


_Channels = dict[int, list[_Heard]]


def combine_voices(played: Played, instruments: list[Instrument], loop: range | None) -> Played:
    """Leave no more voices than the SNES has channels. Raises ValueError if too many are heard at once.

    `loop` is the part that repeats, in log steps, or None if the song ends.
    """
    if len(played) <= CHANNELS:
        return played
    channels = {voice: _heard(sounds, instruments, loop) for voice, sounds in played.items()}
    while len(channels) > CHANNELS:
        channels = (_without_a_voice(channels, math.inf, loop) or _without_a_voice(channels, BETWEEN_PHRASES, loop)
                    or _note_by_note(channels, loop))
    return {voice: [(sound.sound, sound.number) for sound in sounds] for voice, sounds in channels.items()}


def fades_at(sound: Sound, instrument: Instrument) -> float:
    """The log step from where you don't hear a sound anymore, if no other in its channel cuts it off."""
    # The song can be tuned half a semitone up at most, and a lower note lasts longer.
    pitch = hit_pitch(min(speed for _, speed in sound.speeds)) if isinstance(sound, Hit) else midi(sound.hz) - 0.5
    return min(sound.start + instrument.lasts(pitch) * vgm.RATE, instrument.silent_from(sound))


def _heard(sounds: PlayedSounds, instruments: list[Instrument], loop: range | None) -> list[_Heard]:
    """How long you hear each sound of a voice: at most until the next one."""
    heard = []
    starts = [sound.start for sound, _ in sounds]
    for (sound, number), next_start in zip(sounds, [*starts[1:], starts_again(starts, loop)]):
        until = math.ceil(min(fades_at(sound, instruments[number]), next_start))
        heard.append(_Heard(sound.start, until, number, sound))
    return heard


def _without_a_voice(channels: _Channels, longest_rest: float, loop: range | None) -> _Channels | None:
    """Move everything that one voice plays to the others, if that's possible, so that instruments change the least.

    A part with a longer rest than `longest_rest` is split there.
    """
    ways = [_moved(channels, voice, longest_rest, loop) for voice in channels]
    return min((way for way in ways if way), key=lambda way: sum(map(_changes, way.values())), default=None)


def _moved(channels: _Channels, voice: int, longest_rest: float, loop: range | None) -> _Channels | None:
    """The channels after each part of a voice went to where it fits best, if it fits anywhere."""
    others = {channel: sounds for channel, sounds in channels.items() if channel != voice}
    for part in sorted(_parts(channels[voice], longest_rest), key=len, reverse=True):
        able = {channel: both for channel, sounds in others.items() if (both := _together(sounds, part, loop))}
        if not able:
            return None
        best = min(able, key=lambda channel: _changes(able[channel]) - _changes(others[channel]))
        others[best] = able[best]
    return others


def _parts(sounds: list[_Heard], longest_rest: float) -> list[list[_Heard]]:
    """What each instrument plays, split at long rests."""
    by_instrument: dict[int, list[_Heard]] = {}
    for sound in sounds:
        by_instrument.setdefault(sound.number, []).append(sound)
    parts = []
    for same in by_instrument.values():
        parts.append(same[:1])
        for before, sound in pairwise(same):
            if sound.start - before.until > longest_rest:
                parts.append([])
            parts[-1].append(sound)
    return parts


def _together(sounds: list[_Heard], part: list[_Heard], loop: range | None) -> list[_Heard] | None:
    """A channel's sounds with some more, or None if you'd hear two at once."""
    both = sorted([*sounds, *part], key=_start)
    is_free = all(before.until <= sound.start for before, sound in pairwise(both))
    return both if is_free and both[-1].until <= starts_again(map(_start, both), loop) else None


def _start(sound: _Heard) -> int:
    return sound.start


def _changes(sounds: list[_Heard]) -> int:
    """How often a channel changes its instrument."""
    return sum(before.number != after.number for before, after in pairwise(sounds))


def _note_by_note(channels: _Channels, loop: range | None) -> _Channels:
    """Let each voice keep its channel except the emptiest ones, and move single notes to where there's room.

    If a note has to go where another voice plays, it takes the channel that isn't needed again for the longest time.
    """
    kept = sorted(sorted(channels, key=lambda voice: len(channels[voice]))[-CHANNELS:])
    out: _Channels = {channel: [] for channel in kept}
    voices = [(sound, voice) for voice, sounds in channels.items() for sound in sounds]
    for sound, voice in sorted(voices, key=lambda pair: pair[0].start):
        free = [channel for channel in kept if _is_free(out[channel], sound, loop)]
        if not free:
            raise ValueError(f"more than {CHANNELS} voices are heard at once at {sound.start / vgm.RATE:.2f} s, "
                             "and the SNES can't play more")
        out[voice if voice in free else max(free, key=lambda channel: _next_start(channels[channel], sound.start))
            ].append(sound)
    return out


def _is_free(sounds: list[_Heard], sound: _Heard, loop: range | None) -> bool:
    """Whether a sound can come after some others, also when the song starts again."""
    if not sounds:
        return True
    return sounds[-1].until <= sound.start and sound.until <= starts_again(map(_start, chain(sounds, [sound])), loop)


def _next_start(sounds: list[_Heard], time: int) -> float:
    """When a voice plays again."""
    index = bisect.bisect_left(sounds, time, key=_start)
    return sounds[index].start if index < len(sounds) else math.inf
