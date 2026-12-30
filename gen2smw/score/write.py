"""Write down what the composer wrote: put the notes on the beat, and give them bends and lengths."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from itertools import count, groupby, pairwise
from typing import TypeVar

from gen2smw.instruments.instrument import Instrument, Played
from gen2smw.instruments.sample import decibels_per_second
from gen2smw.reading import vgm
from gen2smw.reading.drums import Hit
from gen2smw.reading.song import Song, Sound
from gen2smw.score.bars import find_meter, find_pickup
from gen2smw.score.beat import FRAME_SECONDS, place_sounds
from gen2smw.score.bends import mark_lowered, pitch_and_bend, vibratos, write_bends
from gen2smw.score.clock import Clock, find_clock
from gen2smw.score.lengths import Length, choose_lengths
from gen2smw.score.notation import (
    PHRASE_BARS,
    SIXTEENTH,
    SLOWEST_TICK,
    Event,
    Score,
    SideChange,
    Slide,
    Swell,
    TempoChange,
    VibratoChange,
    ticks_to_settle,
)
from gen2smw.score.placed_note import PlacedNote, PlacedSound
from gen2smw.score.swells import cut_swells, loudness, side_changes, write_swells

FADED = 24  # dB; what is this much softer than when a note was let go isn't heard anymore
FIRST_LATE = 0.010  # seconds; about how late AddmusicK starts the first notes, because it sets up all channels then

_Change = TypeVar("_Change", VibratoChange, Swell, SideChange)


def write_score(song: Song, played: Played, instruments: list[Instrument]) -> Score:
    """Turn the song into notes that AddmusicK can play. `played` is what each SNES channel plays, from `arrange`."""
    clock = find_clock(song, played)
    sounds = _placed_sounds(played, clock, loops_to_start=song.loop == 0)
    notes = _placed_notes(sounds, instruments, song.tuning, clock, None)
    bar, beat = find_meter(0 if clock.changes else clock.looped // SIXTEENTH, notes)
    pickup = find_pickup([note for note in notes if note.start < min(clock.changes, default=math.inf)], bar)
    for looped_sounds, loop in _ways_to_loop(sounds, song.loop, clock.looped, bar, pickup):
        notes = _placed_notes(looped_sounds, instruments, song.tuning, clock, loop)
        if not _holds_other_notes(notes):
            break
    skips = _skips(clock, max(note.start for note in notes), bar, pickup)
    if song.loop == 0:
        skips = _with_skip(skips, loop.stop, bar)
    notes = [replace(note, start=_counted(note.start, skips)) for note in notes]
    notes = write_bends(notes, bar, [instrument.wait(clock.shortest_tick) for instrument in instruments])
    notes = write_swells(notes)
    channels = _events(notes, bar, instruments, has_changes=bool(clock.changes))
    end = _counted(loop.stop, skips) if loop else max(
        *(events[-1].start + events[-1].length for events in channels.values()),
        *(_counted(sound.start, skips) + _ringing(sound, instruments, clock) for sound in looped_sounds))
    loop_start = loop and loop.start and _counted(loop.start, skips)
    return Score(bar, beat, math.ceil(end / bar), _tempo(clock.stretches[0].tick), channels, skips, loop_start,
                 _tempo_changes(clock, skips))


def _tempo_changes(clock: Clock, skips: tuple[range, ...]) -> tuple[TempoChange, ...]:
    """The changes, first to last. The one where the song loops is at its start."""
    starts = [start % clock.looped if clock.looped else start for start in clock.changes]
    changes = zip(starts, clock.stretches[1:])
    return tuple(sorted(TempoChange(_counted(start, skips), _tempo(stretch.tick)) for start, stretch in changes))


def _tempo(tick: float) -> int:
    """AddmusicK's closest tempo."""
    return round(SLOWEST_TICK / tick - 1)


def _placed_sounds(played: Played, clock: Clock, loops_to_start: bool) -> list[PlacedSound]:
    """All sounds on the beat, channel by channel. If the song loops to its start, one on its end is on the start."""
    placed: dict[int, list[PlacedSound]] = {channel: [] for channel in played}
    for stretch, sounds in clock.divide(played):
        begin = round(stretch.seconds * vgm.RATE)
        since_begin = {channel: [(replace(sound, start=sound.start - begin), number) for sound, number in same_channel]
                       for channel, same_channel in sounds.items()}
        for channel, ticks in place_sounds(since_begin, stretch.tick).items():
            for tick, (sound, number) in zip(ticks, sounds[channel]):
                start = stretch.start + tick
                placed[channel].append(PlacedSound(channel, start % clock.looped if loops_to_start else start, number,
                                                   sound))
    return _in_order([sound for same_channel in placed.values() for sound in same_channel])


def _ways_to_loop(sounds: list[PlacedSound], loop_seconds: float | None, length: int, bar: int,
                  pickup: int) -> Iterator[tuple[list[PlacedSound], range | None]]:
    """The sounds, and the ticks of the loop if there is one. After an intro it can start on any bar line."""
    if loop_seconds is None:
        yield sounds, None
    elif not loop_seconds:
        yield sounds, range(length)
    else:
        intro = [sound for sound in sounds if sound.original.start < loop_seconds * vgm.RATE]
        looped = [sound for sound in sounds if sound.original.start >= loop_seconds * vgm.RATE]
        # The last sounds of the loop aren't in the intro yet.
        after = 1 + max([*(sound.start for sound in intro), *(sound.start - length for sound in looped)])
        for start in count(after + (pickup - after) % bar, bar):
            again = [_later(sound, length) for sound in looped if sound.start < start]
            yield _in_order([*sounds, *again]), range(start, start + length)


def _skips(clock: Clock, last: int, bar: int, pickup: int) -> tuple[range, ...]:
    """What is left out before the first bar line, and before every new tempo that stays for a bar or more.

    Such a tempo starts new bars, and four of them, so whole bars can be left out too. `last` is the last note's start.
    """
    skips = (range(PHRASE_BARS * bar - pickup),) if pickup else ()
    for start, until in pairwise([*clock.changes, last]):
        if until - start >= bar:
            skips = _with_skip(skips, start, PHRASE_BARS * bar)
    return skips


def _with_skip(skips: tuple[range, ...], tick: int, bars: int) -> tuple[range, ...]:
    """Leave out what is missing at a tick to the next multiple of so many ticks, if anything is."""
    at = _counted(tick, skips)
    return (*skips, range(at, at + -at % bars)) if at % bars else skips


def _counted(tick: int, skips: tuple[range, ...]) -> int:
    """A tick if the ones that are left out count too."""
    for skip in skips:
        if tick >= skip.start:
            tick += len(skip)
    return tick


def _in_order(sounds: list[PlacedSound]) -> list[PlacedSound]:
    """Channel by channel, without changing the order of those."""
    channels = [*dict.fromkeys(sound.channel for sound in sounds)]
    return sorted(sounds, key=lambda sound: (channels.index(sound.channel), sound.start))


def _later(sound: PlacedSound, ticks: int) -> PlacedSound:
    return replace(sound, start=sound.start + ticks)


def _placed_notes(sounds: list[PlacedSound], instruments: list[Instrument], tuning: float, clock: Clock,
                  loop: range | None) -> list[PlacedNote]:
    """The sounds as notes, with the room they have until the next one in their channel."""
    notes = []
    for channel, same_channel in groupby(sounds, key=lambda sound: sound.channel):
        in_channel = list(same_channel)
        for placed, until in zip(in_channel, _next_starts(in_channel, loop)):
            sound, instrument, room = placed.original, instruments[placed.instrument], until - placed.start
            if not room:
                raise ValueError(f"channel {channel + 1} has two notes on one beat, {sound.start / vgm.RATE:.2f} s in")
            tick = clock.stretch_at(placed.start).tick
            pitch, bend = pitch_and_bend(sound, instrument, tuning, tick, room)
            if bend and clock.stretch_at(placed.start + len(bend.path) - 1).tick != tick:
                raise ValueError(f"channel {channel + 1} bends a note while the tempo changes, which isn't supported")
            wanted = (instrument.let_go(sound) - sound.start) / vgm.RATE + FIRST_LATE * (placed.start == 0)
            lasts = instrument.lasts(min(bend.path) if bend and isinstance(sound, Hit) else pitch)
            vibrato, vibrato_changes = vibratos(sound, instrument, tuning, tick)
            ticks = partial(clock.ticks, placed.start)
            sides = side_changes(sound, ticks)
            notes.append(PlacedNote(channel, placed.start, placed.instrument, pitch, bend, room,
                                    clock.ticks(placed.start, wanted), clock.ticks(placed.start, lasts), tick,
                                    clock.ticks(placed.start, _rings_until(sound, instrument)),
                                    vibrato=vibrato, vibrato_changes=vibrato_changes,
                                    loudness=loudness(sound, instrument, sides, ticks, room), sides=sides,
                                    seam=_ticks_to_seam(placed.start, loop)))
    return notes


def _rings_until(sound: Sound, instrument: Instrument) -> float:
    """Seconds until you don't hear a sound's ring anymore, if it has a release."""
    if not instrument.release:
        return 0.0
    fades = min(instrument.ring, FADED / -decibels_per_second(instrument.release))
    return (min(instrument.let_go(sound) + fades * vgm.RATE, sound.cut) - sound.start) / vgm.RATE


def _ringing(placed: PlacedSound, instruments: list[Instrument], clock: Clock) -> int:
    """How many ticks a sound takes to end, if it has a release that isn't in its length."""
    sound, instrument = placed.original, instruments[placed.instrument]
    if not instrument.release:
        return 0
    seconds = (min(instrument.silent_from(sound), sound.cut) - sound.start) / vgm.RATE
    return math.ceil(clock.ticks(placed.start, seconds))


def _next_starts(sounds: list[PlacedSound], loop: range | None) -> list[float]:
    """When the next sound of a channel comes after each one. After the last one, the loop starts again."""
    again = math.inf
    if loop:
        again = next((sound.start + len(loop) for sound in sounds if sound.start in loop), loop.stop)
    return [*(sound.start for sound in sounds[1:]), again]


def _ticks_to_seam(start: int, loop: range | None) -> float:
    if not loop:
        return math.inf
    return (loop.start if start < loop.start else loop.stop) - start


def _holds_other_notes(notes: list[PlacedNote]) -> bool:
    """Whether a channel holds one note from the intro into the loop, and another one from the loop's end."""
    held: dict[int, set[tuple]] = {}
    for note in notes:
        if min(note.wanted, note.lasts, note.room) > note.seam + FRAME_SECONDS / note.tick:
            held.setdefault(note.channel, set()).add((note.seam, note.instrument, note.pitch, note.wanted))
    return any(len(different) > 1 for different in held.values())


def _events(notes: list[PlacedNote], bar: int, instruments: list[Instrument],
            has_changes: bool) -> dict[int, list[Event]]:
    """The notes of each channel, with their lengths. `has_changes` is whether the song changes its tempo."""
    channels: dict[int, list[Event]] = {}
    for note, length in zip(notes, choose_lengths(notes, bar)):
        event = _event(note, length)
        if has_changes and (instruments[note.instrument].vibrato or event.vibrato or event.vibrato_changes):
            event = replace(event, tempo=_tempo(note.tick))
        channels.setdefault(note.channel, []).append(event)
    return {channel: mark_lowered(events) for channel, events in channels.items()}


def _after_slides(changes: tuple[_Change, ...], slides: tuple[Slide, ...]) -> list[_Change]:
    """The changes of something else, a bit later if AddmusicK wouldn't have read the slide before yet."""
    settled = {slide.at: slide.at + ticks_to_settle(slides[:count]) for count, slide in enumerate(slides, 1)}
    return [replace(change, at=max([change.at, *(until for at, until in settled.items() if at < change.at)]))
            for change in changes]


def _event(note: PlacedNote, length: Length) -> Event:
    """Give a note its length, without the slides that would be too close to its end."""
    slides = tuple(slide for count, slide in enumerate(note.slides, 1)
                   if slide.at <= length.ticks - ticks_to_settle(note.slides[:count]))
    changes, swells, sides = (tuple(change for change in _after_slides(changes, slides) if change.at < length.ticks)
                              for changes in (note.vibrato_changes, note.swells, note.sides))
    swells = tuple(cut_swells(swells, note.volume, length.ticks)) if swells else ()
    if any(slide.at < change.at < slide.at + ticks_to_settle(slides[:count], changes)
           for count, slide in enumerate(slides, 1) for change in (*changes, *slides[count:])):
        raise ValueError(f"channel {note.channel + 1} changes a vibrato during quick slides, which isn't supported")
    if length.ticks > note.seam and slides and slides[-1].at > note.seam - ticks_to_settle(slides):
        raise ValueError(f"channel {note.channel + 1} bends a note while the song loops, which isn't supported")
    return Event(note.start, length.ticks, length.gate, note.instrument, note.pitch, slides, vibrato=note.vibrato,
                 vibrato_changes=changes, volume=note.volume, swells=swells, sides=sides)
