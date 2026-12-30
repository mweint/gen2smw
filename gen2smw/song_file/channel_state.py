"""Keep track of what is set at the place in a channel that the writer has reached."""

from __future__ import annotations

from gen2smw.loops.steps import Parts, events_in, instruments_in
from gen2smw.score.notation import FULL_GATE
from gen2smw.song_file.song_facts import VIBRATO_OFF, NamedSettings, Preset, SongFacts


class ChannelState:
    """What a note doesn't have to say again. None is for what it does have to say. Only the methods change this.

    AddmusicK reads the octave and q from top to bottom, also in loops. So after a phrase that is only played by its
    number, they're still what they were before that.
    """

    def __init__(self, song: SongFacts, parts: Parts) -> None:
        manners = {song.manner_of(event) for event in events_in(parts)}
        self.song = song
        self.has_several_octaves = len({manner.octave for manner in manners}) > 1
        self.has_several_gates = len({manner.gate for manner in manners}) > 1
        self.has_several_instruments = len(instruments_in(parts)) > 1

        self.preset: Preset | None = None
        self.vibrato: str | None = VIBRATO_OFF  # its command, also if it isn't clear which instrument is set
        self.octave: int | None = None
        self.octave_set_by: int | None = None  # the instrument whose name sets it, so that you don't see it in the line
        self.seen_octave: int | None = None  # the last one that you do see
        self.gate: int | None = FULL_GATE
        self.volume: int | None = None  # it also is None if all notes of the instrument have the same
        self.line_instruments: set[int] = set()  # the ones in this line so far
        self.after_several = False  # whether the line or phrase before has several instruments

    def set_instrument(self, preset: Preset, settings: NamedSettings) -> None:
        """After an instrument's name and the vibrato of its first note."""
        self.preset, self.vibrato = preset, preset.vibrato
        self.volume = settings.volume
        self.after_several = False
        if settings.octave is not None:
            self.octave, self.octave_set_by = settings.octave, preset.instrument
        if settings.gate is not None:
            self.gate = settings.gate

    def set_vibrato(self, preset: Preset) -> None:
        """After a command that only turns the vibrato on or off."""
        self.preset, self.vibrato = preset, preset.vibrato

    def set_octave(self, octave: int) -> None:
        """After an o, or a slide to another octave."""
        self.octave, self.octave_set_by = octave, None

    def octave_is_clear(self, instrument: int, octave: int) -> bool:
        """Whether you can tell the octave of an instrument's next note from the last one that you see in the line."""
        return self.octave_set_by in (None, instrument) or self.octave == self.seen_octave == octave

    def is_unclear(self, instrument: int) -> bool:
        """Whether an instrument is named even if it's still set.

        The notes of one with a single pitch, such as a drum, all look the same after a line with several instruments.
        """
        return self.after_several and self.song.instruments[instrument].has_one_pitch

    def set_gate(self, gate: int) -> None:
        self.gate = gate

    def set_volume(self, volume: int) -> None:
        self.volume = volume

    def forget_preset(self) -> None:
        self.preset = None

    def end_note(self, preset: Preset, gate: int, octave: int) -> None:
        """After a note. `preset` is what it leaves behind."""
        self.preset, self.vibrato = preset, preset.vibrato
        self.gate = gate
        self.octave = octave
        if self.octave_set_by is None:
            self.seen_octave = octave
        self.line_instruments.add(preset.instrument)
        self.after_several = False

    def end_line(self) -> None:
        if self.line_instruments:  # or else it's only a bracket
            self.after_several = len(self.line_instruments) > 1
        self.line_instruments = set()

    def start_song_loop(self, parts: Parts) -> None:
        """Forget what isn't the same when the song comes back to the / in a channel with these parts."""
        self.end_line()
        self.preset = self.song.preset_at_loop(parts)
        last = events_in(parts)[-1]
        if self.vibrato != self.song.preset_after(last).vibrato:
            self.vibrato = None
        if self.song.loop and self.has_several_octaves:
            self.octave = None
        if self.gate != last.gate:
            self.gate = None
        if self.volume != last.volume_after:
            self.volume = None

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
        if self.song.manner_of(events[0]).octave != self.song.pitches_of(events[-1])[-1].octave:
            self.octave = None
        volumes = self.song.volumes_before[body] if has_label else {events[-1].volume_after}
        if volumes != {self.volume}:
            self.volume = None

        presets = self.song.presets_before[body]
        # A phrase that starts with the preset that is set now doesn't name it. It's set before the phrase elsewhere,
        # but that isn't enough if it changes before the phrase is played again.
        is_right = self.preset == self.song.preset_of(events[0])
        needs_preset = has_label and is_right and body not in self.song.preset_changers
        if len(presets) == 1:
            self.preset = next(iter(presets))
        elif not needs_preset and self.preset != self.song.preset_after(events[-1]):
            self.preset = None
        vibratos = self.song.vibratos_before[body]
        # If it names its first instrument, nothing has to be set before it, so its vibrato can be any of these.
        is_set_before = self.preset and not self.is_unclear(events[0].instrument)
        self.vibrato = self.preset.vibrato if is_set_before else next(iter(vibratos)) if len(vibratos) == 1 else None

    def end_loop(self, body: Parts, is_written_out: bool) -> None:
        """After the notes of a loop, or after the number of a phrase."""
        events = events_in(body)
        instruments = instruments_in(body)
        if events:
            self.preset = self.song.preset_after(events[-1])
            self.vibrato = self.preset.vibrato
            self.volume = events[-1].volume_after
        if is_written_out:
            self.after_several = False
            self.line_instruments = instruments
            return
        self.after_several = len(instruments) > 1
        self.line_instruments |= instruments
        # What the phrase ends with isn't set here, but it's easy to think that it is.
        if self.octave != self.song.pitches_of(events[-1])[-1].octave:
            self.octave = None
        if self.gate != events[-1].gate:
            self.gate = None
