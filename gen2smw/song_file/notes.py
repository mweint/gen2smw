"""Write one note after another, with its bends."""

from __future__ import annotations

from itertools import pairwise

from gen2smw.loops.steps import Parts, Step, events_in
from gen2smw.reading.ym2612 import Speakers
from gen2smw.score.notation import LONGEST_NOTE, Event, Slide
from gen2smw.song_file.channel_state import ChannelState
from gen2smw.song_file.codes import stop_slide
from gen2smw.song_file.note_lengths import best_default, single_length, tied_length
from gen2smw.song_file.pitches import WrittenPitch
from gen2smw.song_file.song_facts import NamedSettings, SongFacts

# $EE only goes up. A semitone down and all the way up again leaves room to go down. These words stand for that.
BEND, UNBEND = "bend", "unbend"
ALL_THE_WAY_UP = 255  # for $EE
MOVE = "$FA$02"  # what plays a channel higher or lower than it's written
LEGATO = "legato"  # on before a note that is held over the loop point, and off again after that
PANS = {Speakers.RIGHT: 0, Speakers.BOTH: 10, Speakers.LEFT: 20}  # AddmusicK's y
SLIDE_NOWHERE = "$DD$00$01"  # to the same note, for an $EE that comes before the vibrato has started


class NoteWriter:
    """Writes the notes of one channel. The instrument, octave, length and q are only written when they change."""

    def __init__(self, song: SongFacts, named: list[NamedSettings], state: ChannelState, parts: Parts) -> None:
        self.song = song
        self.set_by_name = named
        self.state = state
        self.named: list[Event] = []  # the notes that come right after an instrument's name
        self.left_bent: int | None = None  # what $EE a note left for the next one, if it isn't what is normal
        lengths = [length for event in events_in(parts) for length in _lengths_between_commands(event)]
        self.default_length = best_default(lengths)

    def note(self, step: Step, after: Step | None = None, is_last: bool = False) -> str:
        """A note with its bends, and what has to be set before it. `after` is the note right after it, if there is one.

        The channel's last one leaves its bend as it is.
        """
        event = step.event
        pitches = self.song.pitches_of(event)
        words = []
        if self.needs_preset(event):
            words.append(self.set_preset(event))
        words += self.volume(event)
        if step.hold and step.hold.has_legato:
            words.append(LEGATO)
        if step.bend:
            words.append(BEND)
        words += self.gate(event)
        words += self._pitch_and_slides(event, pitches)
        self.state.end_note(self.song.preset_after(event), event.gate, pitches[-1].octave)
        self.state.set_volume(event.volume_after)
        if after and self._bends_again(step, after):
            self.left_bent = pitches[-1].fraction
        elif not is_last and not step.hold:
            words += self.set_back(event, step.unbend)
        return " ".join(words)

    def _bends_again(self, step: Step, after: Step) -> bool:
        """Whether the next note sets $EE before anything else can need it."""
        event = after.event
        return (not (step.hold or step.unbend or step.event.sides or after.bend or self.needs_preset(event))
                and self.song.pitches_of(event)[0].fraction != self._normal_fraction(event))

    def held(self, step: Step) -> str:
        """The rest of a note that is held over the loop point, with what changes in it."""
        event = step.hold.event
        before_loop = event.length - step.ticks
        changes = [(at - before_loop, commands) for at, commands in self._changes(event).items() if at >= before_loop]
        words = [LEGATO] if step.hold.has_legato else []
        for (at, commands), (end, _) in pairwise([(0, []), *changes, (step.ticks, [])]):
            words += commands
            words += [f"^{self._length(end - at)}"] if end > at else []
        if any(change.at >= before_loop for change in event.vibrato_changes) and self.state.preset:
            self.state.set_vibrato(self.song.preset_after(event))
        if any(swell.at >= before_loop for swell in event.swells):
            self.state.set_volume(event.volume_after)
        return " ".join([*words, *self.set_back(event, step.unbend)])

    def set_back(self, event: Event, unbend: bool) -> list[str]:
        """What sets the tuning and the speakers back after a note."""
        words = _change_fraction(self.song.pitches_of(event)[-1].fraction, self._normal_fraction(event))
        speakers = self.song.instruments[event.instrument].speakers
        words += [pan(speakers)] if event.sides and event.sides[-1].speakers != speakers else []
        return [*words, UNBEND] if unbend else words

    def rest(self, ticks: int) -> str:
        """A rest. If it's whole bars, those are written one by one."""
        bars, left = divmod(ticks, self.song.bar)
        return "r" + (self._length(ticks) if left else "^".join([self._length(self.song.bar)] * bars))

    def set_preset(self, event: Event) -> str:
        """The instrument's name, which also sets its octave and q, or only its vibrato."""
        before, preset = self.state.preset, self.song.preset_of(event)
        if before and before.instrument == preset.instrument and before.vibrato != preset.vibrato:
            self.state.set_vibrato(preset)
            return preset.vibrato
        settings = self.set_by_name[preset.instrument]
        is_set_by_name = preset.instrument not in self.song.set_by_channel
        self.state.set_instrument(preset, settings.manner if is_set_by_name else None, settings.volume)
        self.named.append(event)
        words = [self.song.names[preset.instrument]]
        if event.volume != settings.volume and self.song.stops_slides(preset.instrument):
            words.append(stop_slide(event.volume))
            self.state.set_volume(event.volume)
        if preset.vibrato != self.song.vibratos[preset.instrument]:
            words.append(preset.vibrato)
        return " ".join(words)

    def volume(self, event: Event) -> list[str]:
        """The volume of a note, if it changes."""
        if event.volume == self.state.volume:
            return []
        self.state.set_volume(event.volume)
        return [f"v{event.volume}"]

    def gate(self, event: Event) -> list[str]:
        """The q of a note, if it changes."""
        if event.gate == self.state.gate:
            return []
        self.state.set_gate(event.gate)
        return [f"q{event.gate}f"]

    def needs_preset(self, event: Event) -> bool:
        """Whether the instrument or its vibrato has to be written.

        The notes of an instrument with one pitch, such as a drum, all look the same. So after a line with several
        instruments, its name is written even if it's still set.
        """
        is_unclear = self.state.after_several and self.song.instruments[event.instrument].has_one_pitch
        return is_unclear or self.song.preset_of(event) != self.state.preset

    def _pitch_and_slides(self, event: Event, pitches: list[WrittenPitch]) -> list[str]:
        lengths = _lengths_between_commands(event)
        changes = self._changes(event)
        # A $DD waits from the start of the note or tie before it, so that has to be written as one length.
        # An $EE or a change of something else counts right away, so then the $DD can't wait.
        slide_waits = (event.slides_far and event.slides[0].at == lengths[0] and sum(lengths[:2]) <= LONGEST_NOTE
                       and pitches[0].fraction == pitches[1].fraction and event.slides[0].at not in changes)
        first_length = single_length(sum(lengths[:2])) if slide_waits else self._length(lengths[0])

        before = self._normal_fraction(event) if self.left_bent is None else self.left_bent
        self.left_bent = None
        words = [*_change_fraction(before, pitches[0].fraction), *changes.get(0, []),
                 self._letter(pitches[0]) + first_length]
        slides = {slide.at: (slide, *both) for slide, both in zip(event.slides, pairwise(pitches))}
        for at, length in zip(_commands_at(event), lengths[1:]):
            slide, before, after = slides.get(at, (None, pitches[0], pitches[0]))
            words += changes.get(at, [])
            words += _change_fraction(before.fraction, after.fraction)
            if slide and slide.has_command:
                letter = _octave_steps(after.octave - before.octave) + after.letter  # a slide can't go to an o
                words += self._slide(slide, letter, length, waits=slide_waits and slide is event.slides[0])
            else:
                words.append(f"^{self._length(length)}")
        return words

    def _changes(self, event: Event) -> dict[int, list[str]]:
        """The commands for what changes within a note besides its pitch, by the tick into it."""
        commands = [*zip((change.at for change in event.vibrato_changes), self.song.vibrato_changes(event)),
                    *((side.at, pan(side.speakers)) for side in event.sides),
                    *((swell.at, f"$E8${swell.ticks:02X}${swell.volume:02X}" if swell.ticks else f"v{swell.volume}")
                      for swell in event.swells)]
        return {at: [command for when, command in commands if when == at] for at in [0, *event.changes]}

    def _normal_fraction(self, event: Event) -> int:
        """What $EE is set to between notes."""
        return ALL_THE_WAY_UP if event.lowered else self.song.fractions[event.instrument]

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
        """The note's name, after its octave if that changes."""
        before = self.state.octave
        if before is None or abs(pitch.octave - before) > 1:
            return f"o{pitch.octave} {pitch.letter}"
        return _octave_steps(pitch.octave - before) + pitch.letter

    def _length(self, ticks: int) -> str:
        return "" if ticks == self.default_length else tied_length(ticks)


def move_channel(semitones: int) -> str:
    """The command that plays a channel so many semitones higher than it's written."""
    return f"{MOVE}${semitones % 256:02X}"


def pan(speakers: Speakers) -> str:
    """The command that plays a channel in some speakers."""
    return f"y{PANS[speakers]}"


def _commands_at(event: Event) -> list[int]:
    """The ticks within a note where it slides, or where something else changes."""
    return sorted({*(slide.at for slide in event.slides), *event.changes})


def _lengths_between_commands(event: Event) -> list[int]:
    """The ticks up to the first command, from there to the next one, and so on to the end of the note."""
    return [end - start for start, end in pairwise([0, *_commands_at(event), event.length])]


def _change_fraction(before: int, after: int) -> list[str]:
    """The command that bends a note to another fraction of a semitone, if it isn't the same."""
    return [] if before == after else [f"$EE${after:02X}"]


def _octave_steps(octaves_up: int) -> str:
    return "<" * -octaves_up + ">" * octaves_up
