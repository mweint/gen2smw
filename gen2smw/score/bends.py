"""Read how the notes bend, and write the same bend the same way in every bar."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from gen2smw.instruments.instrument import Instrument
from gen2smw.reading import vgm
from gen2smw.reading.drums import Hit
from gen2smw.reading.fm_notes import Note, midi
from gen2smw.reading.song import Sound
from gen2smw.score.beat import FRAME_SECONDS
from gen2smw.score.follow import Written, follow
from gen2smw.score.notation import Event, Slide
from gen2smw.score.placed_note import PITCH_TOLERANCE, Bend, PlacedNote


@dataclass(frozen=True)
class _SharedBend:
    """A bend that several notes have in common."""

    bend: Bend
    written: Written
    indexes: list[int]  # of the notes


def pitch_and_bend(sound: Sound, instrument: Instrument, tuning: float, tick: float,
                   room: int) -> tuple[float, Bend | None]:
    """The pitch a sound starts at, and how it bends in the `room` ticks that it has."""
    if isinstance(sound, Hit):
        return 0.0, None
    times, pitches = _heard_pitches(sound, instrument, tuning)
    if np.ptp(pitches) <= PITCH_TOLERANCE:
        return min(pitches, key=lambda pitch: abs(pitch - round(pitch))), None
    length = min(room, math.ceil((sound.end - sound.start) / vgm.RATE / tick))
    offsets = np.linspace(-FRAME_SECONDS, FRAME_SECONDS, 9)  # up to a frame early or late
    seconds = np.arange(length) * tick + offsets[:, None]
    paths = np.array(pitches)[np.searchsorted(times, seconds, "right").clip(1) - 1]
    on_time = paths[len(offsets) // 2]
    return pitches[0], Bend(on_time, paths.min(axis=0) - PITCH_TOLERANCE, paths.max(axis=0) + PITCH_TOLERANCE)


def _heard_pitches(note: Note, instrument: Instrument, tuning: float) -> tuple[np.ndarray, list[float]]:
    """When a note goes to each pitch, in seconds after its start, and the pitches in semitones."""
    # You can't hear a bend after the sound is gone, and the game may set the next note's pitch a frame early.
    gone = note.start + instrument.lasts(midi(note.hz) - tuning) * vgm.RATE
    until = min(note.end - vgm.FRAME, gone)
    heard = [(time, hz) for time, hz in note.pitches if time == note.start or time < until]
    times = (np.array([time for time, _ in heard]) - note.start) / vgm.RATE
    return times, [_rounded(midi(hz) - tuning) for _, hz in heard]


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
            slides = _mark_early(shared.bend, shared.written, waits[instrument])
            for index in shared.indexes:
                out[index] = replace(notes[index], pitch=shared.written.pitch, slides=slides)
    return out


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
        early = slide.ticks == 0 and bool(off[slide.at:min(wait + 1, end)].any())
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
