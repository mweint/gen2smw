"""Cut a song out of its log: its intro and one full loop, or all of it if it ends."""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, replace
from functools import cache, cached_property
from itertools import pairwise

import numpy as np

from gen2smw.emulator import SNES_RATE, render_note
from gen2smw.reading import drums, fm_notes, square_notes
from gen2smw.reading.drums import Drum, Hit
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.game_vibrato import with_vibrato
from gen2smw.reading.sn76489 import SquarePatch, is_melodic
from gen2smw.reading.vgm import FRAME, RATE, UNHEARD, Log
from gen2smw.reading.ym2612 import Patch

TIMING_SLACK = 0.025 * RATE  # how much two passes may differ in timing
STARTING_UP = 0.25 * RATE  # how long the first pass may be different, because the game is still getting ready
SWITCHED_ON = 0.001 * RATE  # how briefly games switch a voice on when they only set it up
LONGEST_CLICK = 0.012  # seconds
FAINTEST_RING = 0.03  # of the peak of the same note when it's held
LISTENING = 0.1  # seconds
LOWEST, HIGHEST = 1.3, 16000  # Hz; an operator can play up to 15 times as high as its voice
FAINTEST = 0.001  # of full scale

Sound = Note | Hit
Voices = dict[int, list[Sound]]  # some have both notes and hits


@dataclass(frozen=True)
class Song:
    """A song up to where it loops or ends. Times count from its first sound."""

    seconds: float
    voices: Voices
    drums: tuple[Drum, ...]
    loop: float | None = 0.0  # the second it loops back to, or None if it ends
    frame: int = FRAME  # how long the game's are, in log steps

    @property
    def loop_steps(self) -> range | None:
        """The part that loops, in log steps."""
        return None if self.loop is None else range(round(self.loop * RATE), round(self.seconds * RATE))

    @cached_property
    def tuning(self) -> float:
        """Semitones above concert pitch."""
        notes = [sound for sounds in self.voices.values() for sound in sounds if _is_melodic(sound)]
        if not notes:
            return 0.0
        # Average on a circle, because just below one semitone is close to just above it.
        turns = np.exp(2j * np.pi * np.array([fm_notes.midi(note.hz) for note in notes]))
        return float(np.angle(turns.mean()) / 2 / np.pi)


def starts_again(starts: Iterable[int], loop: range | None) -> float:
    """When the first sound of the loop comes again after its end. `starts` are a channel's, in order."""
    return next((start + len(loop) for start in starts if start >= loop.start), math.inf) if loop else math.inf


def is_struck(sound: Sound) -> bool:
    """Whether the game starts a sound. If an envelope that repeats does, it isn't on a beat."""
    return isinstance(sound, Hit) or not sound.strikes_again


def _is_melodic(sound: Sound) -> bool:
    """Whether it isn't a drum or noise."""
    if isinstance(sound, Hit):
        return False
    return not isinstance(sound.patch, SquarePatch) or is_melodic(sound.patch.waveform, sound.hz)


def read_song(log: Log) -> Song:
    """Read a whole song. What loops is read from its second pass, when the end still rings into the start."""
    log_drums = drums.read(log)
    passes = _passes(log, log_drums.hits)
    if log.loop is None:
        sounds, loop = passes, None
        end = max(sound.end for sound in sounds)
    else:
        period = log.length - log.loop
        loop = _loop_start(passes, log.loop, period)
        end = loop + period
        sounds = [*(sound for sound in passes if sound.start < loop),
                  *(moved(sound, -period) for sound in _second_pass(passes, range(end, end + period), log.frame))]
    first = min(sound.start for sound in sounds)
    voices = _by_voice([moved(sound, -first) for sound in sounds])
    notes = [sound for sounds in voices.values() for sound in sounds if isinstance(sound, Note)]
    known = dict(zip(notes, with_vibrato(notes)))
    voices = {voice: [known.get(sound, sound) for sound in sounds] for voice, sounds in voices.items()}
    if loop is None:
        song = Song((end - first) / RATE, voices, log_drums.drums, None, log.frame)
    else:
        intro = max(loop - first, 0)  # a loop can start just before its first sound
        song = Song((intro + period) / RATE, voices, log_drums.drums, intro / RATE, log.frame)
    return replace(song, voices=_with_cuts(song, log.length - first))


def _second_pass(passes: list[Sound], times: range, frame: int) -> list[Sound]:
    """What starts in the second pass. If the log loops just after the next one has started, that starts again."""
    again = {identity(sound) for sound in passes if times.stop <= sound.start < times.stop + frame}
    return [sound for sound in passes if sound.start in times
            and not (sound.start > times.stop - frame and identity(sound) in again)]


def _with_cuts(song: Song, logged: int) -> Voices:
    """The voices, whose notes know when the next sound cuts them off, if the game doesn't do that before.

    If none does, that's where the log ends.
    """
    voices: Voices = {}
    for voice, sounds in song.voices.items():
        starts = [sound.start for sound in sounds]
        nexts = [*starts[1:], logged if song.loop is None else starts_again(starts, song.loop_steps)]
        voices[voice] = [sound if isinstance(sound, Hit) else replace(sound, cut=min(sound.cut, cut))
                         for sound, cut in zip(sounds, nexts)]
    return voices


def read_passes(log: Log) -> Voices:
    """Everything that each voice plays in the log, and in the next two passes of its loop if it has one."""
    return _by_voice(_passes(log, drums.read(log).hits))


def _notes(log: Log) -> list[Note]:
    """The notes that you can hear."""
    return [*(note for note in fm_notes.read(log) if _is_audible(note)), *square_notes.read(log)]


def _passes(log: Log, hits: tuple[Hit, ...]) -> list[Sound]:
    """Everything in the log, and in the next two passes of its loop if it has one."""
    if log.loop is None:
        return [*_notes(log), *hits]
    looped, laters = _looped(log)
    return [*_notes(play_on(log)), *(hit for hit in hits if hit.start < looped.start),
            *(moved(hit, later) for later in laters for hit in hits if hit.start in looped)]


def play_on(log: Log) -> Log:
    """The log and the next two passes of its loop, if it has one."""
    if log.loop is None:
        return log
    looped, laters = _looped(log)
    commands = [command for command in log.commands if command.time < looped.start]
    commands += [command._replace(time=command.time + later)
                 for later in laters for command in log.commands if command.time in looped]
    return replace(log, commands=tuple(commands), length=log.length + laters[-1], loop=None)


def _looped(log: Log) -> tuple[range, range]:
    """The log steps that loop, and how much later each pass is."""
    period = log.length - log.loop
    # Notes on the loop point can be logged just before it, and then again just before the end.
    return range(log.loop - UNHEARD, log.length - UNHEARD), range(0, 3 * period, period)


def _loop_start(passes: list[Sound], logged: int, period: int) -> int:
    """When the part starts that is played again from then on. The log can loop back to somewhere later."""
    first = [sound for sound in passes if sound.start < logged - TIMING_SLACK]
    later = [moved(sound, -period) for sound in passes if sound.start >= period - UNHEARD]
    second = [sound for sound in later if sound.start < logged - TIMING_SLACK]
    different = [*_missing(first, later), *_missing(second, passes)]
    if max((sound.start for sound in different), default=0) <= STARTING_UP:
        return -UNHEARD
    last_difference = max(sound.end if _changes_while_held(sound) else sound.start for sound in different)
    # Between two sounds, so that both passes are cut in the same place
    until = logged - TIMING_SLACK if last_difference < logged else math.inf
    starts = sorted(sound.start for sound in [*passes, *later] if last_difference <= sound.start < until)
    return next(((before + after) // 2 for before, after in pairwise(starts) if after - before > TIMING_SLACK),
                max(logged - UNHEARD, last_difference))


def _changes_while_held(sound: Sound) -> bool:
    """Whether a sound can need several notes on the SNES. Then the loop would play those that come after its start."""
    return isinstance(sound, Note) and (bool(sound.changes) or isinstance(sound.patch, Patch) and sound.patch.repeats)


def _missing(sounds: list[Sound], others: list[Sound]) -> list[Sound]:
    """The sounds that aren't among the others."""
    alike: dict[Hashable, list[Sound]] = {}
    for sound in others:
        alike.setdefault(identity(sound), []).append(sound)
    return [sound for sound in sounds
            if not any(same_times(sound, other) for other in alike.get(identity(sound), ()))]


def same_times(sound: Sound, other: Sound) -> bool:
    """Whether they start at about the same time and are about as long."""
    longer = (sound.end - sound.start) - (other.end - other.start)
    return abs(sound.start - other.start) < TIMING_SLACK and abs(longer) < TIMING_SLACK


def identity(sound: Sound) -> Hashable:
    """What it is, on whichever voice. The game can put it on another one the next time."""
    if isinstance(sound, Hit):
        return (sound.drum, tuple(speed for _, speed in sound.speeds), sound.speakers,
                tuple(speakers for _, speakers in sound.sides))
    return round(fm_notes.midi(sound.hz)), sound.patch, sound.attenuation, sound.speakers


def _is_audible(note: Note) -> bool:
    """Whether you hear a note. One that is let go right away has to ring on, and a slow one has to get going."""
    if not any(LOWEST <= hz <= HIGHEST for hz in (note.hz, *(hz for _, hz in note.operator_pitches))):
        return False
    alone = replace(moved(note, -note.start), voice=0, cut=0)  # so that equal notes are only rendered once
    if note.end - note.start < SWITCHED_ON:
        return _rings(alone)
    return not note.patch.starts_slowly or _gets_going(alone)


@cache
def _rings(note: Note) -> bool:
    """Whether a note that is let go right away rings on for longer than a click.

    Games make those clicks when they set up a voice.
    """
    released = abs(render_note(note, note.end / RATE, LISTENING))
    held = abs(render_note(note, LISTENING, LISTENING))
    return released[round(LONGEST_CLICK * SNES_RATE):].max() > FAINTEST_RING * held.max()


@cache
def _gets_going(note: Note) -> bool:
    """Whether a note that gets louder slowly is held for long enough to hear it."""
    seconds = note.end / RATE
    return abs(render_note(note, seconds, seconds + LISTENING)).max() > FAINTEST


def _by_voice(sounds: list[Sound]) -> Voices:
    voices: Voices = {}
    for sound in sorted(sounds, key=lambda sound: sound.start):
        voices.setdefault(sound.voice, []).append(sound)
    return {voice: _without_replaced(voices[voice]) for voice in sorted(voices)}


def _without_replaced(sounds: list[Sound]) -> list[Sound]:
    """If a voice gets two sounds on one beat, the game starts them a frame apart and only the last one counts."""
    return [sound for sound, after in zip(sounds, [*sounds[1:], None])
            if not after or after.start - sound.start > FRAME + UNHEARD]


def moved(sound: Sound, steps: int) -> Sound:
    """The same sound, so many log steps later."""
    later = replace(sound, start=sound.start + steps, end=sound.end + steps)
    if isinstance(sound, Hit):
        return replace(later, later_speeds=tuple((time + steps, speed) for time, speed in sound.later_speeds))
    return replace(later, pitches=tuple((time + steps, hz) for time, hz in sound.pitches),
                   later_vibratos=tuple((time + steps, vibrato) for time, vibrato in sound.later_vibratos),
                   cut=sound.cut + steps)
