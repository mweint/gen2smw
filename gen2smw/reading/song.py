"""Cut one full loop of the song out of its log."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, replace
from functools import cache, cached_property

import numpy as np

from gen2smw.emulator import SNES_RATE, render_note
from gen2smw.reading import drums, fm_notes
from gen2smw.reading.drums import Hit
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.vgm import FRAME, RATE, UNHEARD, Command, Log
from gen2smw.reading.ym2612 import DRUM_VOICE

TIMING_SLACK = 0.02 * RATE  # how much two passes may differ in timing
DRUMS_IN = 0.25 * RATE  # how long the drums may be missing at the very start
LONGEST_CLICK = 0.012  # seconds
FAINTEST_RING = 0.03  # of the peak of the same note when it's held
LISTENING = 0.1  # seconds

Sound = Note | Hit
Voices = dict[int, list[Sound]]  # the drum voice has both notes and hits
Onset = tuple[int, Hashable]  # when something starts and what it is


@dataclass(frozen=True)
class Song:
    """One loop of a song. Times count from its start."""

    seconds: float
    voices: Voices
    drum_samples: tuple[bytes, ...]  # each drum's, unsigned 8-bit
    drum_rate: float  # Hz

    @cached_property
    def tuning(self) -> float:
        """Semitones above concert pitch."""
        notes = [sound for sounds in self.voices.values() for sound in sounds if isinstance(sound, Note)]
        if not notes:
            return 0.0
        # Average on a circle, because just below one semitone is close to just above it.
        turns = np.exp(2j * np.pi * np.array([fm_notes.midi(note.hz) for note in notes]))
        return float(np.angle(turns.mean()) / 2 / np.pi)


def read_song(log: Log) -> Song:
    """The song as it sounds from the second pass on, with the end still ringing into the start."""
    if log.loop is None:
        raise ValueError("the song doesn't loop, which isn't supported")
    period = log.length - log.loop
    repeat_from = log.loop - UNHEARD  # notes on the loop point can be logged just before it
    notes = [note for note in fm_notes.read(_with_repeat(log, repeat_from, period)) if _is_audible(note)]
    log_drums = drums.read(log)
    hits = [*log_drums.hits, *(_moved(hit, period) for hit in log_drums.hits if hit.start >= repeat_from)]
    if not _loops_to_start(notes, hits, log.loop, period):
        raise ValueError(f"the song loops to {log.loop / RATE:.2f} s, not to its start: intros aren't supported")
    return Song(period / RATE, _second_pass([*notes, *hits], period), log_drums.samples, log_drums.rate)


def _with_repeat(log: Log, repeat_from: int, period: int) -> Log:
    """The log with everything from the loop point on a second time."""
    repeat = [Command(time + period, port, register, value)
              for time, port, register, value in log.commands if time >= repeat_from]
    commands = sorted([*log.commands, *repeat], key=lambda command: command.time)
    return replace(log, commands=tuple(commands), length=log.length + period)


def _is_audible(note: Note) -> bool:
    """Whether you hear a note. One that is let go right away has to ring on."""
    if note.end - note.start >= UNHEARD:
        return True
    return _rings(replace(_moved(note, -note.start), voice=0))  # so that equal notes are only rendered once


@cache
def _rings(note: Note) -> bool:
    """Whether a note that is let go right away rings on for longer than a click.

    Games make those clicks when they set up a voice.
    """
    released = abs(render_note(note, note.end / RATE, LISTENING))
    held = abs(render_note(note, LISTENING, LISTENING))
    return released[round(LONGEST_CLICK * SNES_RATE):].max() > FAINTEST_RING * held.max()


def _second_pass(sounds: list[Sound], period: int) -> Voices:
    """What each voice plays in the second pass, with times from its start."""
    start = period - UNHEARD
    voices: Voices = {}
    for sound in sorted(sounds, key=lambda sound: sound.start):
        if start <= sound.start < start + period:
            voice = DRUM_VOICE if isinstance(sound, Hit) else sound.voice
            voices.setdefault(voice, []).append(_moved(sound, -period))
    return {voice: _without_replaced(voices[voice]) for voice in sorted(voices)}


def _without_replaced(sounds: list[Sound]) -> list[Sound]:
    """If a voice gets two sounds on one beat, the game starts them a frame apart and only the last one counts."""
    return [sound for sound, after in zip(sounds, [*sounds[1:], None])
            if not after or after.start - sound.start > FRAME + UNHEARD]


def _moved(sound: Sound, steps: int) -> Sound:
    moved = replace(sound, start=sound.start + steps, end=sound.end + steps)
    if isinstance(sound, Hit):
        return moved
    return replace(moved, pitches=tuple((time + steps, hz) for time, hz in sound.pitches))


def _loops_to_start(notes: list[Note], hits: list[Hit], loop: int, period: int) -> bool:
    """Whether the song loops back to its start, not to somewhere after an intro.

    If so, everything before the loop point is played again at the start of the second pass.
    """
    first_notes, second_notes = _note_onsets(notes, 0, loop), _note_onsets(notes, period, loop)
    first_hits, second_hits = _hit_onsets(hits, 0, loop), _hit_onsets(hits, period, loop)
    if _missing(first_notes, second_notes) or _missing(second_notes, first_notes) or _missing(first_hits, second_hits):
        return False
    return all(time <= DRUMS_IN for time, _ in _missing(second_hits, first_hits))


def _note_onsets(notes: list[Note], start: int, length: int) -> list[Onset]:
    """The notes of a pass that starts at `start`, except in the drum voice, where drums can cover them."""
    return [(note.start - start, (note.voice, round(fm_notes.midi(note.hz)), note.patch, note.attenuation))
            for note in notes if note.voice != DRUM_VOICE and _starts_in(note, start, length)]


def _hit_onsets(hits: list[Hit], start: int, length: int) -> list[Onset]:
    return [(hit.start - start, hit.drum) for hit in hits if _starts_in(hit, start, length)]


def _starts_in(sound: Sound, start: int, length: int) -> bool:
    return start - UNHEARD <= sound.start < start + length - TIMING_SLACK


def _missing(onsets: list[Onset], others: list[Onset]) -> list[Onset]:
    """The onsets that aren't among the others at about the same time."""
    return [(time, sound) for time, sound in onsets
            if not any(sound == other and abs(time - other_time) < TIMING_SLACK for other_time, other in others)]
