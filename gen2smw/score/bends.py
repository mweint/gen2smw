"""Read how the notes bend, and write the same bend the same way in every bar."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.tuning import PITCH_TOLERANCE, hit_pitch
from gen2smw.reading import vgm
from gen2smw.reading.drums import Hit
from gen2smw.reading.fm_notes import Note, midi
from gen2smw.reading.held_sound import LaterVibratos
from gen2smw.reading.song import Sound
from gen2smw.score.clock import Clock
from gen2smw.score.follow import Written, follow
from gen2smw.score.notation import (
    LONGEST_WAIT,
    SETTLE,
    SIXTY_FOURTH,
    Event,
    Slide,
    VibratoChange,
    ticks_to_settle,
)
from gen2smw.score.placed_note import Bend, PlacedNote


@dataclass(frozen=True)
class _SharedBend:
    """A bend that several notes have in common."""

    bend: Bend
    written: Written
    indexes: list[int]  # of the notes


def pitch_and_bend(sound: Sound, instrument: Instrument, tuning: float, clock: Clock, start: int,
                   room: float) -> tuple[float, Bend | None]:
    """The pitch of a sound that starts on some tick, and how it bends in the `room` ticks that it has."""
    if isinstance(sound, Hit):
        times, pitches = _hit_pitches(sound)
    else:
        times, pitches = _heard_pitches(sound, instrument, tuning, clock.frame)
    if np.ptp(pitches) <= PITCH_TOLERANCE:
        return min(pitches, key=lambda pitch: abs(pitch - round(pitch))), None
    length = min(room, math.ceil(clock.ticks(start, (sound.end - sound.start) / vgm.RATE)))
    offsets = np.linspace(-clock.frame, clock.frame, 9)  # up to a frame early or late
    if isinstance(sound, Hit):
        # AddmusicK plays a change a tick late. You hear that if a drum goes far at once, so it can't be later.
        offsets = offsets[offsets >= 0]
    seconds = clock.seconds(start, length) + offsets[:, None]
    steps = np.searchsorted(times, seconds, "right").clip(1) - 1
    now = steps[np.flatnonzero(offsets == 0)[0]]
    path, paths = np.array(pitches)[now], np.array(pitches)[steps]
    lowest, highest = (limit[now] for limit in _turns(np.array(pitches)))
    low = np.maximum(paths.min(axis=0), lowest) - PITCH_TOLERANCE
    return pitches[0], Bend(path, low, np.minimum(paths.max(axis=0), highest) + PITCH_TOLERANCE)


def _turns(pitches: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How low and how high each pitch of a bend may be. If it turns there, that's as far as the pitch before or after.

    You would miss a short turn without that, because each pitch may be a bit early or late.
    """
    before, after = np.append(pitches[0], pitches[:-1]), np.append(pitches[1:], pitches[-1])
    above, below = np.maximum(before, after), np.minimum(before, after)
    return np.where(pitches > above, above, -math.inf), np.where(pitches < below, below, math.inf)


def vibratos(sound: Sound, instrument: Instrument, tuning: float, clock: Clock,
             start: int) -> tuple[VibratoChange | None, tuple[VibratoChange, ...]]:
    """The vibrato that a sound waits for, if it isn't its instrument's, and those that come after the first."""
    if isinstance(sound, Hit):
        return None, ()
    until = _heard_until(sound, instrument, tuning, clock.frame)
    ticks = {_on_64th(clock.ticks(start, (time - sound.start) / vgm.RATE)): vibrato
             for time, vibrato in _new_vibratos(sound) if time < until}
    changes = [VibratoChange(at, vibrato.hz, vibrato.cents) if vibrato else VibratoChange(at, 0, 0)
               for at, vibrato in ticks.items()]
    if changes and not instrument.vibrato and changes[0].at <= LONGEST_WAIT:
        return changes[0], tuple(changes[1:])
    return None, tuple(changes)


def _new_vibratos(note: Note) -> LaterVibratos:
    """Those that come after a note's first vibrato. You don't hear where one starts over, and AddmusicK's can't."""
    before = [note.own_vibrato, *(vibrato for _, vibrato in note.later_vibratos)]
    return tuple(new for last, new in zip(before, note.later_vibratos) if not (last and last.starts_over_as(new[1])))


def _on_64th(ticks: float) -> int:
    return round(ticks / SIXTY_FOURTH) * SIXTY_FOURTH


def _heard_until(note: Note, instrument: Instrument, tuning: float, frame: float) -> float:
    """When a change of a note's pitch isn't heard anymore, in log steps. `frame` is in seconds."""
    # The sound can be gone, and the game may set the next note's pitch a frame early.
    gone = note.start + instrument.lasts(midi(note.hz) - tuning) * vgm.RATE
    return min(note.end - frame * vgm.RATE, gone)


def _heard_pitches(note: Note, instrument: Instrument, tuning: float,
                   frame: float) -> tuple[np.ndarray, list[float]]:
    """When a note goes to each pitch, in seconds after its start, and the pitches in semitones.

    With vibrato, that's the middle of it.
    """
    center = instrument.vibrato.center / 100 if instrument.vibrato else 0
    until = _heard_until(note, instrument, tuning, frame)
    heard = [(time, hz) for time, hz in note.pitches if time == note.start or time < until]
    times = (np.array([time for time, _ in heard]) - note.start) / vgm.RATE
    return times, [_middle(midi(hz) - tuning, center) for _, hz in heard]


def _hit_pitches(hit: Hit) -> tuple[np.ndarray, list[float]]:
    """The same for a drum hit that changes its speed."""
    times = (np.array([time for time, _ in hit.speeds]) - hit.start) / vgm.RATE
    return times, [_rounded(hit_pitch(speed)) for _, speed in hit.speeds]


def _middle(pitch: float, center: float) -> float:
    """The middle of a vibrato, `center` semitones above a pitch. One of the two is on a semitone if it's close."""
    middle = _rounded(pitch + center)
    return middle if middle.is_integer() else round(_rounded(pitch) + center, 2)


def _rounded(pitch: float) -> float:
    """Round a pitch to its semitone if it's close, or else to a hundredth."""
    return float(round(pitch)) if abs(pitch - round(pitch)) <= PITCH_TOLERANCE else round(pitch, 2)


def write_bends(notes: list[PlacedNote], bar: int, waits: list[int]) -> list[PlacedNote]:
    """Write the bends. In every bar that has the same one it's the same, if that doesn't take more commands.

    `waits` is how many ticks each instrument's vibrato waits.
    """
    by_place: dict[tuple[int, int], list[_SharedBend]] = {}
    for index, note in enumerate(notes):
        if note.bend:
            _share(note.bend, index, by_place.setdefault((note.start % bar, note.instrument), []))
    out = list(notes)
    for (_, instrument), shared_bends in by_place.items():
        for shared in shared_bends:
            for index in shared.indexes:
                note = notes[index]
                wait = note.vibrato.at if note.vibrato else waits[instrument]
                slides = _mark_early(shared.bend, shared.written, wait)
                out[index] = replace(note, pitch=shared.written.pitch, slides=_while_held(slides, note))
    return out


def _while_held(slides: tuple[Slide, ...], note: PlacedNote) -> tuple[Slide, ...]:
    """The slides that a note has time for. A longer one that bends the same way can have more."""
    return tuple(slide for count, slide in enumerate(slides, 1)
                 if slide.at < len(note.bend.path) and slide.at <= note.room - ticks_to_settle(slides[:count]))


def _share(bend: Bend, index: int, shared_bends: list[_SharedBend]) -> None:
    """Add a note to the first shared bend that suits it, or start a new one."""
    written = follow(bend)
    for i, shared in enumerate(shared_bends):
        both = shared.bend.both(bend)
        if both:
            written_both = follow(both)
            if written_both.cost <= max(shared.written.cost, written.cost):
                shared_bends[i] = _SharedBend(both, written_both, [*shared.indexes, index])
                return
    shared_bends.append(_SharedBend(bend, written, [index]))


def _mark_early(bend: Bend, written: Written, wait: int) -> tuple[Slide, ...]:
    """Mark the small steps that can't wait. With vibrato, AddmusicK only plays them once that has started."""
    slides, heard = [], written.pitch
    ends = [*(slide.at for slide in written.slides[1:]), len(bend.path)]
    for slide, end in zip(written.slides, ends):
        off = (heard < bend.low) | (heard > bend.high)
        early = slide.ticks == 0 and end - slide.at >= SETTLE and bool(off[slide.at:min(wait + 1, end)].any())
        slides.append(replace(slide, early=early))
        if early or end > wait:
            heard = slide.pitch
    return tuple(slides)


def mark_lowered(events: list[Event]) -> list[Event]:
    """A channel's notes, with those of the instruments marked that bend down from a semitone."""
    slide_far = {event.instrument for event in events if event.slides_far}
    bend_down = {event.instrument for event in events
                 if event.slides and max(event.pitches) == math.floor(min(event.pitches)) + 1}
    return [replace(event, lowered=event.instrument in bend_down - slide_far) for event in events]
