"""Write one note after another, with its bends."""

from __future__ import annotations

from itertools import pairwise

from gen2smw.loops.steps import Parts, Step, events_in
from gen2smw.score.notation import LONGEST_NOTE, Event, Slide
from gen2smw.song_file.channel_state import ChannelState
from gen2smw.song_file.note_lengths import best_default, single_length, tied_length
from gen2smw.song_file.pitches import WrittenPitch
from gen2smw.song_file.song_facts import VIBRATO_OFF, Manner, SongFacts

# $EE only goes up. A semitone down and all the way up again leaves room to go down. These words stand for that.
BEND, UNBEND = "bend", "unbend"
ALL_THE_WAY_UP = 255  # for $EE
SLIDE_NOWHERE = "$DD$00$01"  # to the same note, for an $EE that comes before the vibrato has started


class NoteWriter:
    """Writes the notes of one channel. The instrument, octave, length and q are only written when they change."""

    def __init__(self, song: SongFacts, manners: list[Manner], state: ChannelState, parts: Parts) -> None:
        self.song = song
        self.manners = manners  # the octave and q that each instrument's name sets
        self.state = state
        self.named: list[Event] = []  # the notes that come right after an instrument's name
        lengths = [length for event in events_in(parts) for length in _lengths_between_slides(event)]
        self.default_length = best_default(lengths)

    def note(self, step: Step) -> str:
        """A note with its bends, and what has to be set before it."""
        event = step.event
        pitches = self.song.pitches_of(event)
        words = []
        if self._needs_preset(event):
            words.append(self.set_preset(event))
        if step.bend:
            words.append(BEND)
        if event.gate != self.state.gate:
            words.append(f"q{event.gate}f")
        words += self._pitch_and_slides(event, pitches)
        if step.unbend:
            words.append(UNBEND)
        self.state.end_note(event.instrument, event.gate, pitches[-1].octave)
        return " ".join(words)

    def rest(self, ticks: int) -> str:
        """A rest. If it's whole bars, those are written one by one."""
        bars, left = divmod(ticks, self.song.bar)
        return "r" + (self._length(ticks) if left else "^".join([self._length(self.song.bar)] * bars))

    def set_preset(self, event: Event) -> str:
        """The instrument's name, which also sets its octave and q, or only its vibrato."""
        before, preset = self.state.preset, self.song.preset_of(event)
        if before and before.instrument == preset.instrument and before.vibrato_off != preset.vibrato_off:
            self.state.set_vibrato(preset)
            return VIBRATO_OFF if preset.vibrato_off else self.song.vibratos[preset.instrument]
        is_set_by_name = preset.instrument not in self.song.set_by_channel
        self.state.set_instrument(preset, self.manners[preset.instrument] if is_set_by_name else None)
        self.named.append(event)
        name = self.song.names[preset.instrument]
        return f"{name} {VIBRATO_OFF}" if preset.vibrato_off else name

    def _needs_preset(self, event: Event) -> bool:
        """Whether the instrument or its vibrato has to be written.

        The notes of an instrument with one pitch, such as a drum, all look the same. So after a line with several
        instruments, its name is written even if it's still set.
        """
        is_unclear = self.state.after_several and self.song.instruments[event.instrument].has_one_pitch
        return is_unclear or self.song.preset_of(event) != self.state.preset

    def _pitch_and_slides(self, event: Event, pitches: list[WrittenPitch]) -> list[str]:
        lengths = _lengths_between_slides(event)
        # A $DD waits from the start of the note or tie before it, so that has to be written as one length.
        # An $EE counts right away, so then the $DD can't wait.
        slide_waits = (event.slides_far and sum(lengths[:2]) <= LONGEST_NOTE
                       and pitches[0].fraction == pitches[1].fraction)
        first_length = single_length(sum(lengths[:2])) if slide_waits else self._length(lengths[0])
        normal = ALL_THE_WAY_UP if event.lowered else 0

        words = [*_change_fraction(normal, pitches[0].fraction), self._letter(pitches[0]) + first_length]
        for slide, (before, after), length in zip(event.slides, pairwise(pitches), lengths[1:]):
            words += _change_fraction(before.fraction, after.fraction)
            if slide.ticks or slide.early:
                letter = _octave_steps(after.octave - before.octave) + after.letter  # a slide can't go to an o
                words += self._slide(slide, letter, length, waits=slide_waits and slide is event.slides[0])
            else:
                words.append(f"^{self._length(length)}")
        return words + _change_fraction(pitches[-1].fraction, normal)

    def _slide(self, slide: Slide, letter: str, length: int, waits: bool) -> list[str]:
        """The part of a note from this slide on. If the slide `waits`, the length of that is already written."""
        delay = slide.at if waits else 0
        command = SLIDE_NOWHERE if slide.early else f"$DD${delay:02X}${slide.ticks:02X}"
        words = [] if waits else [f"^{single_length(min(length, LONGEST_NOTE))}"]
        words.append(command + letter)
        if length > LONGEST_NOTE:
            words.append(f"^{self._length(length - LONGEST_NOTE)}")
        return words

    def _letter(self, pitch: WrittenPitch) -> str:
        """The note's name, after its octave if that changes or isn't known."""
        if self.state.octave is None:
            return f"o{pitch.octave} {pitch.letter}"
        octaves_up = pitch.octave - self.state.octave
        if abs(octaves_up) > 1 or (octaves_up and self.state.after_phrase):
            return f"o{pitch.octave} {pitch.letter}"
        return _octave_steps(octaves_up) + pitch.letter

    def _length(self, ticks: int) -> str:
        return "" if ticks == self.default_length else tied_length(ticks)


def _lengths_between_slides(event: Event) -> list[int]:
    """The ticks up to the first slide, from there to the next one, and so on to the end of the note."""
    return [end - start for start, end in pairwise([0, *(slide.at for slide in event.slides), event.length])]


def _change_fraction(before: int, after: int) -> list[str]:
    """The command that bends a note to another fraction of a semitone, if it isn't the same."""
    return [] if before == after else [f"$EE${after:02X}"]


def _octave_steps(octaves_up: int) -> str:
    return "<" * -octaves_up + ">" * octaves_up
