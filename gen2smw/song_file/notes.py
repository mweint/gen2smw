"""Write one note after another, with its bends."""

from __future__ import annotations

from itertools import pairwise
from typing import NamedTuple

from gen2smw.loops.steps import Parts, Step, steps_in
from gen2smw.score.notation import LONGEST_NOTE, Event, Slide
from gen2smw.song_file.channel_state import ChannelState
from gen2smw.song_file.codes import number_codes, pan, restore_code, run_codes, stop_slide
from gen2smw.song_file.note_lengths import best_default, single_length, tied_length
from gen2smw.song_file.pitches import WrittenPitch
from gen2smw.song_file.song_facts import NamedSettings, SongFacts

# $EE only goes up. A semitone down and all the way up again leaves room to go down. These words do that and undo it.
BEND, UNBEND = "bend", "unbend"
ALL_THE_WAY_UP = 255  # for $EE
MOVE = "$FA$02"  # what plays a channel higher or lower than it's written
LEGATO = "legato"  # on before a note that is held over the loop point, and off again after that
SLIDE_NOWHERE = "$DD$00$01"  # to the same note, for an $EE that comes before the vibrato has started


class Named(NamedTuple):
    """A note that comes right after its instrument's name, and what is set before that. None if it isn't known."""

    event: Event
    octave: int | None
    gate: int | None
    vibrato: str | None


class NoteWriter:
    """Writes the notes of one channel. The instrument, octave, length and q are only written when they change."""

    def __init__(self, song: SongFacts, named: list[NamedSettings], state: ChannelState, parts: Parts) -> None:
        self.song = song
        self.set_by_name = named
        self.state = state
        self.named: list[Named] = []
        self.with_new_vibrato: list[Event] = []  # the notes that come right after a command for only that
        self.left_bent: int | None = None  # what $EE a note left for the next one, if it isn't what is normal
        lengths = [length for step in steps_in(parts) if step.event
                   for length in _lengths(self._places(step.event, self._commands(step)), 0, step.ticks)]
        self.default_length = best_default(lengths, song.has_triplets)

    def note(self, step: Step, after: Step | None = None, is_last: bool = False) -> str:
        """A note with its bends, and what has to be set before it. `after` is the note right after it, if there is one.

        The channel's last one leaves its bend as it is.
        """
        event = step.event
        pitches = self.song.pitches_of(event)
        words, times_named = [], len(self.named)
        is_on_its_own = is_last or bool(step.hold)
        if self.needs_preset(event):
            words.append(self.set_preset(event, restores=is_on_its_own))
        words += self.volume(event)
        if step.hold and step.hold.has_legato:
            words.append(LEGATO)
        if step.bend:
            words.append(BEND)
        words += self.gate(event)
        words += self._pitch_and_slides(step, pitches)
        self.state.end_note(self.song.preset_after(event), event.gate, self._pitch_at(event, step.ticks).octave)
        self.state.set_volume(event.volume_after)
        if after and self._bends_again(step, after):
            self.left_bent = pitches[-1].fraction
        elif not is_on_its_own:
            words += self.set_back(event, step.unbend)
        is_followed_by_another = after and after.event.instrument != event.instrument
        if len(self.named) > times_named and not is_on_its_own and not is_followed_by_another:
            words += self._restore(event)
        return " ".join(words)

    def _restore(self, event: Event) -> list[str]:
        """What sets the envelope back when the next notes start, if the instrument's name doesn't turn that on."""
        code = restore_code(self.song.codes[event.instrument])
        if not code or self.set_by_name[event.instrument].restores:
            return []
        return run_codes([code], number_codes(self.song.codes), [])

    def _bends_again(self, step: Step, after: Step) -> bool:
        """Whether the next note sets $EE before anything else can need it."""
        event = after.event
        return (not (step.hold or step.unbend or step.event.sides or after.bend or self.needs_preset(event))
                and self.song.pitches_of(event)[0].fraction != self._normal_fraction(event))

    def held(self, step: Step) -> str:
        """The rest of a note that is held over the loop point, with its bends and other commands."""
        event = step.hold.event
        seam = event.length - step.ticks
        commands = self._commands(step)
        words = [*([LEGATO] if step.hold.has_legato else []), *self.gate(event)]
        if any(slide.at >= seam for slide in event.slides):
            octave = self._pitch_at(event, seam).octave
            words += [] if octave == self.state.octave else [f"o{octave}"]
            self.state.set_octave(self._pitch_at(event, event.length).octave)
        if seam not in self._places(event, commands):
            words.append(f"^{self._length(_lengths(self._places(event, commands), seam, event.length)[0])}")
        words += self._after_commands(event, commands, seam, event.length)
        if any(swell.at >= seam for swell in event.swells):
            self.state.set_volume(event.volume_after)
        return " ".join([*words, *self.set_back(event, step.unbend)])

    def set_back(self, event: Event, unbend: bool) -> list[str]:
        """What sets the tuning and the speakers back after a note."""
        words = [UNBEND] if unbend else _change_fraction(self.song.pitches_of(event)[-1].fraction, self._normal_fraction(event))
        speakers = self.song.instruments[event.instrument].speakers
        return [*words, pan(speakers)] if event.sides and event.sides[-1].speakers != speakers else words

    def rest(self, ticks: int) -> str:
        """A rest. If it's whole bars, those are written one by one."""
        bars, left = divmod(ticks, self.song.bar)
        return "r" + (self._length(ticks) if left else "^".join([self._length(self.song.bar)] * bars))

    def set_preset(self, event: Event, with_vibrato: bool = True, restores: bool = True) -> str:
        """The instrument's name with the vibrato, if that isn't set, or only that.

        `restores` is whether the envelope is also set back when the next note starts, and not only from the one after it.
        """
        before, preset = self.state.preset, self.song.preset_of(event)
        if before and before != preset == before._replace(vibrato=preset.vibrato):
            self.state.set_vibrato(preset)
            self.with_new_vibrato.append(event)
            return preset.vibrato
        settings = self.set_by_name[preset.instrument]
        self.named.append(Named(event, self.state.octave, self.state.gate, self.state.vibrato))
        words = [self.song.names[preset.instrument]]
        if event.volume != settings.volume and self.song.stops_slides(preset.instrument):
            words.append(stop_slide(event.volume))
            settings = settings._replace(volume=event.volume)
        if with_vibrato and preset.vibrato not in (settings.vibrato, self.state.vibrato):
            words.append(preset.vibrato)
        self.state.set_instrument(preset, settings)
        return " ".join([*words, *(self._restore(event) if restores else [])])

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
        """Whether the instrument or its vibrato has to be written."""
        return self.state.is_unclear(event.instrument) or self.song.preset_of(event) != self.state.preset

    def _pitch_and_slides(self, step: Step, pitches: list[WrittenPitch]) -> list[str]:
        """A note up to the end of its step, which is where the song loops if it's held longer."""
        event, commands = step.event, self._commands(step)
        lengths = _lengths(self._places(event, commands), 0, step.ticks)
        # A $DD waits from the start of the note or tie before it, so that has to be written as one length.
        # An $EE or another command counts right away, so then the $DD can't wait.
        slide_waits = (event.slides_far and event.slides[0].at == lengths[0] and sum(lengths[:2]) <= LONGEST_NOTE
                       and pitches[0].fraction == pitches[1].fraction and event.slides[0].at not in commands)
        first_length = single_length(sum(lengths[:2]), self.song.has_triplets) if slide_waits else self._length(lengths[0])
        before = self._normal_fraction(event) if self.left_bent is None else self.left_bent
        self.left_bent = None
        if step.bend:
            before = None  # it's still what is normal for a note that isn't lowered
        return [*_change_fraction(before, pitches[0].fraction), *commands.pop(0, []),
                self._letter(pitches[0], event.instrument) + first_length,
                *self._after_commands(event, commands, 0, step.ticks, slide_waits)]

    def _after_commands(self, event: Event, commands: dict[int, list[str]], start: int, end: int,
                        slide_waits: bool = False) -> list[str]:
        """The commands within these ticks of a note, each with a tie up to the next one.

        If the first slide waits, the length of that is already written.
        """
        pitches = self.song.pitches_of(event)
        slides = {slide.at: (slide, *both) for slide, both in zip(event.slides, pairwise(pitches))}
        places = [at for at in self._places(event, commands) if start <= at < end]
        words = []
        for at, until in pairwise([*places, end]):
            slide, before, after = slides.get(at, (None, pitches[0], pitches[0]))
            words += commands.get(at, [])
            words += _change_fraction(before.fraction, after.fraction)
            if slide and slide.has_command:
                letter = _octave_steps(after.octave - before.octave) + after.letter  # a slide can't go to an o
                words += self._slide(slide, letter, until - at, waits=slide_waits and slide is event.slides[0])
            else:
                words.append(f"^{self._length(until - at)}")
        return words

    def _commands(self, step: Step) -> dict[int, list[str]]:
        """What a note sets while it's held, but for its bends, by the ticks into it."""
        event = step.event or step.hold.event
        begin = 0 if step.event else event.length - step.ticks
        commands = {begin + change.tick: [f"t{change.tempo}"] for change in step.tempos}
        for at, words in self.song.commands_within(event).items():
            commands.setdefault(at, []).extend(words)
        return commands

    def _places(self, event: Event, commands: dict[int, list[str]]) -> list[int]:
        """The ticks within a note where it slides, or where it has other commands."""
        return sorted({slide.at for slide in event.slides} | commands.keys())

    def _pitch_at(self, event: Event, tick: int) -> WrittenPitch:
        """The one that a note has right before some tick."""
        return self.song.pitches_of(event)[sum(slide.at < tick for slide in event.slides)]

    def _normal_fraction(self, event: Event) -> int:
        """What $EE is set to between notes."""
        return ALL_THE_WAY_UP if event.lowered else self.song.fractions[event.instrument]

    def _slide(self, slide: Slide, letter: str, length: int, waits: bool) -> list[str]:
        """The part of a note from this slide on. If the slide `waits`, the length of that is already written."""
        delay = slide.at if waits else 0
        command = SLIDE_NOWHERE if slide.early else f"$DD${delay:02X}${slide.ticks:02X}"
        words = [] if waits else [f"^{single_length(min(length, LONGEST_NOTE), self.song.has_triplets)}"]
        words.append(command + letter)
        if length > LONGEST_NOTE:
            words.append(f"^{self._length(length - LONGEST_NOTE)}")
        return words

    def _letter(self, pitch: WrittenPitch, instrument: int) -> str:
        """The note's name, after its octave if that changes."""
        before = self.state.octave
        if before is None or abs(pitch.octave - before) > 1 or not self.state.octave_is_clear(instrument, pitch.octave):
            self.state.set_octave(pitch.octave)
            return f"o{pitch.octave} {pitch.letter}"
        return _octave_steps(pitch.octave - before) + pitch.letter

    def _length(self, ticks: int) -> str:
        return "" if ticks == self.default_length else tied_length(ticks, self.song.has_triplets)


def move_channel(semitones: int) -> str:
    """The command that plays a channel so many semitones higher than it's written."""
    return f"{MOVE}${semitones % 256:02X}"


def _lengths(places: list[int], start: int, end: int) -> list[int]:
    """The ticks from one place in a note to the first of its commands, to the next one, and so on to another place."""
    return [after - before for before, after in pairwise([start, *(at for at in places if start < at < end), end])]


def _change_fraction(before: int | None, after: int) -> list[str]:
    """The command that bends a note to another fraction of a semitone, if it isn't the same. None is for a wrong one."""
    return [] if before == after else [f"$EE${after:02X}"]


def _octave_steps(octaves_up: int) -> str:
    return "<" * -octaves_up + ">" * octaves_up
