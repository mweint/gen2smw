"""Write down what the composer wrote: put the notes on the beat, and give them bends and lengths."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from itertools import count, groupby, pairwise

from gen2smw.instruments.instrument import Instrument, Played
from gen2smw.instruments.own_loudness import Louder, louder_by
from gen2smw.instruments.sample import decibels_per_second
from gen2smw.reading import vgm
from gen2smw.reading.drums import Hit
from gen2smw.reading.song import Song, Sound
from gen2smw.score.bars import WITHOUT_A_BEAT, find_meter, find_pickup
from gen2smw.score.beat import place_sounds
from gen2smw.score.bends import mark_lowered, pitch_and_bend, vibratos, write_bends
from gen2smw.score.clock import Clock, find_clock
from gen2smw.score.lengths import Length, choose_lengths
from gen2smw.score.notation import (
    PHRASE_BARS,
    SETTLE,
    SIXTEENTH,
    SLOWEST_TICK,
    Event,
    Score,
    Slide,
    TempoChange,
    next_free_tick,
    ticks_to_settle,
)
from gen2smw.score.placed_note import PlacedNote, PlacedSound
from gen2smw.score.swells import cut_swells, loudness, side_changes, write_swells

FADED = 24  # dB; what is this much softer than when a note was let go isn't heard anymore
FIRST_LATE = 0.010  # seconds; about how late AddmusicK starts the first notes, because it sets up all channels then



def write_score(song: Song, played: Played, instruments: list[Instrument], louder: Louder | None = None) -> Score:
    """Turn the song into notes that AddmusicK can play. `played` is what each SNES channel plays, from `arrange`.

    `louder` has the notes that are too loud with the volume of their instrument.
    """
    clock = find_clock(song, played)
    sounds = _placed_sounds(song, played, clock)
    louder = louder or {}
    notes = _placed_notes(sounds, instruments, song.tuning, clock, louder, None)
    (bar, beat), pickup = WITHOUT_A_BEAT, 0
    if clock.has_beat:
        bar, beat = find_meter(0 if clock.changes else clock.looped // SIXTEENTH, notes)
        pickup = find_pickup([note for note in notes if note.start < min(clock.changes, default=math.inf)], bar)
    skips = _skips(clock, math.inf if clock.looped else max(note.start for note in notes), bar, pickup)
    for looped_sounds, loop in _ways_to_loop(sounds, song, clock.looped, bar, skips):
        notes = _placed_notes(looped_sounds, instruments, song.tuning, clock, louder, loop)
        if not _holds_other_notes(notes):
            break
    if loop:
        before_end = tuple(skip for skip in skips if skip.start < _counted(loop.stop - 1, skips))
        skips = _with_skip(before_end, loop.stop, bar)
    notes = [replace(note, start=_counted(note.start, skips)) for note in notes]
    notes = write_bends(notes, bar, [instrument.wait(clock.shortest_tick) for instrument in instruments])
    notes = write_swells(notes)
    channels = _events(notes, bar, instruments)
    end = _counted(loop.stop, skips) if loop else max(
        *(events[-1].start + events[-1].length for events in channels.values()),
        *(_counted(sound.start, skips) + _ringing(sound, instruments, clock) for sound in looped_sounds))
    loop_start = loop and loop.start and _counted(loop.start, skips)
    return Score(bar, beat, math.ceil(end / bar), _tempo(clock.stretches[0].tick), channels, skips, loop_start,
                 _tempo_changes(clock, skips, loop))


def _tempo_changes(clock: Clock, skips: tuple[range, ...], loop: range | None) -> tuple[TempoChange, ...]:
    """The changes, first to last. There's one where the loop starts if it ends in another tempo."""
    changes = {tick: tempo for tick, tempo in _tempos(clock) if not loop or tick < loop.stop}
    if loop and _tempo_at(loop.start, clock) != _tempo_at(loop.stop - 1, clock):
        changes[loop.start] = _tempo_at(loop.start, clock)
    return tuple(TempoChange(_counted(tick, skips), changes[tick]) for tick in sorted(changes))


def _tempos(clock: Clock) -> list[tuple[int, int]]:
    """Where AddmusicK's tempo changes, and to what."""
    tempos = [(stretch.start, _tempo(stretch.tick)) for stretch in clock.stretches]
    return [after for before, after in pairwise(tempos) if before[1] != after[1]]


def _tempo_at(tick: int, clock: Clock) -> int:
    return _tempo(clock.stretch_at(tick).tick)


def _tempo(tick: float) -> int:
    """AddmusicK's closest tempo."""
    return round(SLOWEST_TICK / tick - 1)


def _placed_sounds(song: Song, played: Played, clock: Clock) -> list[PlacedSound]:
    """All sounds on the beat, channel by channel. If the song loops to its start, one on its end is on the start."""
    ticks = _ticks(played, clock, song.frame, {})
    if song.loop is not None:
        # A channel can't have two sounds where the loop's end is its start.
        limits = {channel: tick + clock.looped for channel, sounds in played.items()
                  for tick, (sound, _) in reversed([*zip(ticks[channel], sounds)]) if _is_looped(sound, song)}
        if any(ticks[channel][-1] >= limit for channel, limit in limits.items()):
            ticks = _ticks(played, clock, song.frame, limits)
    return _in_order([PlacedSound(channel, tick % clock.looped if song.loop == 0 else tick, number, sound)
                      for channel, sounds in played.items() for tick, (sound, number) in zip(ticks[channel], sounds)])


def _is_looped(sound: Sound, song: Song) -> bool:
    """Whether a sound isn't in the intro."""
    return sound.start >= song.loop * vgm.RATE


def _ticks(played: Played, clock: Clock, frame: int, limits: dict[int, float]) -> dict[int, list[int]]:
    """The ticks that the sounds of each channel start on. They're before its limit, if there's one."""
    ticks: dict[int, list[int]] = {channel: [] for channel in played}
    limits = dict(limits)
    for stretch, sounds in reversed([*clock.divide(played)]):
        begin = round(stretch.seconds * vgm.RATE)
        since_begin = {channel: [(replace(sound, start=sound.start - begin), number) for sound, number in same_channel]
                       for channel, same_channel in sounds.items()}
        limits_here = {channel: limit - stretch.start for channel, limit in limits.items()}
        by_channel = place_sounds(since_begin, stretch.tick / clock.frame, frame, limits_here, stretch.has_beat)
        for channel, placed in by_channel.items():
            ticks[channel] = [*(stretch.start + tick for tick in placed), *ticks[channel]]
            if placed:
                limits[channel] = ticks[channel][0]
    return ticks


def _ways_to_loop(sounds: list[PlacedSound], song: Song, length: int, bar: int,
                  skips: tuple[range, ...]) -> Iterator[tuple[list[PlacedSound], range | None]]:
    """The sounds, and the ticks of the loop if there is one. After an intro it can start on any bar line."""
    if song.loop is None:
        yield sounds, None
    elif song.loop == 0:
        yield sounds, range(length)
    else:
        looped = [sound for sound in sounds if _is_looped(sound.original, song)]
        intro = [sound for sound in sounds if not _is_looped(sound.original, song)]
        # The last sounds of the loop aren't in the intro yet.
        after = 1 + max([*(sound.start for sound in intro), *(sound.start - length for sound in looped)])
        for start in count(after):
            if _counted(start, skips) % bar == 0:
                again = [_later(sound, length) for sound in looped if sound.start < start]
                yield _in_order([*sounds, *again]), range(start, start + length)


def _skips(clock: Clock, last: float, bar: int, pickup: int) -> tuple[range, ...]:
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


def _placed_notes(sounds: list[PlacedSound], instruments: list[Instrument], tuning: float, clock: Clock, louder: Louder,
                  loop: range | None) -> list[PlacedNote]:
    """The sounds as notes, with the room they have until the next one in their channel."""
    notes = []
    tempos = _tempos(clock)
    for channel, same_channel in groupby(sounds, key=lambda sound: sound.channel):
        in_channel = list(same_channel)
        for placed, until in zip(in_channel, _next_starts(in_channel, loop)):
            sound, instrument, room = placed.original, instruments[placed.instrument], until - placed.start
            pitch, bend = pitch_and_bend(sound, instrument, tuning, clock, placed.start, room)
            wanted = (instrument.let_go(sound) - sound.start) / vgm.RATE + FIRST_LATE * (placed.start == 0)
            lasts = instrument.lasts(min(bend.path) if bend and isinstance(sound, Hit) else pitch)
            vibrato, vibrato_changes = vibratos(sound, instrument, tuning, clock, placed.start)
            ticks = partial(clock.ticks, placed.start)
            frame = ticks(clock.frame)
            sides = side_changes(sound, ticks, frame)
            notes.append(PlacedNote(channel, placed.start, placed.instrument, pitch, bend, room,
                                    clock.ticks(placed.start, wanted), clock.ticks(placed.start, lasts),
                                    clock.stretch_at(placed.start).tick, clock.frame,
                                    clock.ticks(placed.start, _rings_until(sound, instrument)),
                                    vibrato=vibrato, vibrato_changes=vibrato_changes,
                                    loudness=loudness(sound, instrument, louder_by(sound, placed.instrument, louder),
                                                      sides, ticks, frame, room),
                                    sides=sides,
                                    tempos=tuple(TempoChange(tick - placed.start, tempo) for tick, tempo in tempos
                                                 if 0 < tick - placed.start < room),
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
        if min(note.wanted, note.lasts, note.room) > note.seam + note.frame / note.tick:
            bend = tuple(note.bend.path) if note.bend else ()
            volumes = tuple(note.loudness.path) if note.loudness else ()
            held.setdefault(note.channel, set()).add((note.seam, note.instrument, note.pitch, note.wanted, bend,
                                                      note.vibrato_changes, volumes, note.sides))
    return any(len(different) > 1 for different in held.values())


def _events(notes: list[PlacedNote], bar: int, instruments: list[Instrument]) -> dict[int, list[Event]]:
    """The notes of each channel, with their lengths."""
    notes = [note if _counts_ticks(note, instruments[note.instrument]) else replace(note, tempos=()) for note in notes]
    channels: dict[int, list[Event]] = {}
    for note, length in zip(notes, choose_lengths(notes, bar)):
        channels.setdefault(note.channel, []).append(_event(note, length))
    return {channel: mark_lowered(events) for channel, events in channels.items()}


def _counts_ticks(note: PlacedNote, instrument: Instrument) -> bool:
    """Whether AddmusicK counts ticks while it plays a note. A note that slides far has no vibrato of its own."""
    if any(slide.ticks for slide in note.slides) and not note.vibrato_changes:
        return replace(instrument, vibrato=None).counts_ticks
    return instrument.counts_ticks or bool(note.vibrato or note.vibrato_changes)


def _event(note: PlacedNote, length: Length) -> Event:
    """Give a note its length, without the slides that would be too close to its end.

    AddmusicK can miss a slide if another command comes too soon after it, so those can be a bit later.
    """
    slides = tuple(slide for count, slide in enumerate(note.slides, 1)
                   if slide.at <= length.ticks - ticks_to_settle(note.slides[:count]))
    ties = [length.ticks]
    if length.ticks > note.seam:
        slides = _off_the_seam(slides, note.seam)
        ties.append(note.seam)

    def free(tick: int) -> int:
        ties.append(next_free_tick(tick, slides, tuple(ties)))
        return ties[-1]

    vibratos, swells, sides = ([replace(change, at=free(change.at)) for change in changes]
                               for changes in (note.vibrato_changes, note.swells, note.sides))
    tempos = [replace(change, tick=free(change.tick)) for change in note.tempos]
    return Event(note.start, length.ticks, length.gate, note.instrument, note.pitch, slides, vibrato=note.vibrato,
                 vibrato_changes=tuple(change for change in vibratos if change.at < length.ticks),
                 tempos=tuple(change for change in tempos if change.tick < length.ticks),
                 volume=note.volume, swells=tuple(cut_swells(swells, note.volume, length.ticks)),
                 sides=tuple(change for change in sides if change.at < length.ticks), rest=length.rest)


def _off_the_seam(slides: tuple[Slide, ...], seam: int) -> tuple[Slide, ...]:
    """The slides of a note that is held while the song loops. One that is too close before that comes right after it."""
    moved = [replace(slide, at=seam) if slide.has_command and seam - SETTLE < slide.at < seam else slide
             for slide in slides]
    return tuple(slide for slide, after in zip(moved, [*moved[1:], None])
                 if not (after and slide.at == seam and after.at < seam + SETTLE))
