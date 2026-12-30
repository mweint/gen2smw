"""Keep track of what is set at the place in a channel that the writer has reached."""

from __future__ import annotations

from gen2smw.loops.steps import Parts, events_in, instruments_in
from gen2smw.score.notation import FULL_GATE
from gen2smw.song_file.song_facts import Manner, Preset, SongFacts


class ChannelState:
    """What a note doesn't have to say again. None is for what it does have to say. Only the methods change this."""

    def __init__(self, song: SongFacts, parts: Parts) -> None:
        manners = {song.manner_of(event) for event in events_in(parts)}
        self.song = song
        self.has_several_octaves = len({manner.octave for manner in manners}) > 1
        self.has_several_gates = len({manner.gate for manner in manners}) > 1
        self.has_several_instruments = len(instruments_in(parts)) > 1

        self.preset: Preset | None = None
        self.octave: int | None = None
        self.gate: int | None = FULL_GATE
        self.after_phrase = False  # which makes > and < hard to follow
        self.line_instruments: set[int] = set()  # the ones in this line so far
        self.after_several = False  # whether the line or phrase before has several instruments

    def set_instrument(self, preset: Preset, manner: Manner | None) -> None:
        """After an instrument's name. That sets a manner too, unless the channel does."""
        self.preset = preset
        self.after_phrase = False
        self.after_several = False
        if manner:
            self.set_manner(manner)

    def set_vibrato(self, preset: Preset) -> None:
        """After a command that only turns the vibrato on or off."""
        self.preset = preset

    def set_manner(self, manner: Manner) -> None:
        self.octave, self.gate = manner

    def forget_preset(self) -> None:
        self.preset = None

    def end_note(self, preset: Preset, gate: int, octave: int) -> None:
        """After a note. `preset` is what it leaves behind."""
        self.preset = preset
        self.gate = gate
        self.octave = octave
        self.after_phrase = False
        self.line_instruments.add(preset.instrument)
        self.after_several = False

    def end_line(self) -> None:
        self.after_several = len(self.line_instruments) > 1
        self.line_instruments = set()

    def start_song_loop(self, parts: Parts) -> None:
        """Forget what isn't the same when the song comes back to the / in a channel with these parts."""
        self.end_line()
        self.preset = self.song.preset_at_loop(parts)
        if self.song.loop and self.has_several_octaves:
            self.octave = None
        if self.gate != events_in(parts)[-1].gate:
            self.gate = None

    def start_loop(self, body: Parts, has_label: bool) -> None:
        """Forget what can be different when the loop is played again. With a label, that can be elsewhere."""
        events = events_in(body)
        if not events:
            return
        if has_label:
            self.after_several = self.has_several_instruments
            if self.has_several_octaves:
                self.octave = None
            if self.has_several_gates:
                self.gate = None
        if events[0].gate != events[-1].gate:
            self.gate = None

        presets = self.song.presets_before[body]
        # A phrase that starts with the preset that is set now doesn't name it. It's set before the phrase elsewhere,
        # but that isn't enough if it changes before the phrase is played again.
        is_right = self.preset == self.song.preset_of(events[0])
        needs_preset = has_label and is_right and body not in self.song.preset_changers
        if len(presets) == 1:
            self.preset = next(iter(presets))
        elif not needs_preset:
            self.preset = None

    def end_loop(self, body: Parts, has_label: bool, is_written_out: bool) -> None:
        """After the notes of a loop, or after the number of a phrase."""
        events = events_in(body)
        instruments = instruments_in(body)
        if events:
            self.preset = self.song.preset_after(events[-1])
        if is_written_out:
            self.after_several = False
            self.line_instruments = instruments
        else:
            self.after_several = len(instruments) > 1
            self.line_instruments |= instruments
        if has_label:
            self._end_phrase(body)

    def _end_phrase(self, body: Parts) -> None:
        """Forget what isn't as in the phrase's last note. After a melody, that's also the octave, to be clear."""
        events = events_in(body)
        is_melody = self.has_several_octaves and len({event.pitch for event in events}) > 1
        if is_melody or self.octave != self.song.pitches_of(events[-1])[-1].octave:
            self.octave = None
        if self.gate != events[-1].gate:
            self.gate = None
        self.after_phrase = True
