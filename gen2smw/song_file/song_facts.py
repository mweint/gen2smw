"""Work out what the writer has to know about the whole song before it starts."""

from __future__ import annotations

from typing import NamedTuple

from gen2smw.instruments.instrument import Instrument
from gen2smw.loops.steps import Loop, Parts, events_in, instruments_in
from gen2smw.score.notation import Event, Score
from gen2smw.song_file.labels import number_phrases
from gen2smw.song_file.pitches import WrittenPitch, written_pitches

VIBRATO_OFF = "$DF"
# AddmusicK only changes the pitch of a note that is playing during a slide or vibrato. A vibrato without any
# depth is enough to let $EE bend it.
VIBRATO_STILL = "$DE$00$00$01"


class Preset(NamedTuple):
    """What a channel is set to play with."""

    instrument: int
    vibrato_off: bool  # for a slide


class Manner(NamedTuple):
    """How a note is played."""

    octave: int
    gate: int

    def __str__(self) -> str:
        return f"o{self.octave} q{self.gate}f"


class SongFacts:
    """The song, and what there is to know about all of it. None of this changes while it's written."""

    def __init__(self, score: Score, channels: list[Parts], instruments: list[Instrument], names: list[str]) -> None:
        self.bar = score.bar  # ticks
        self.quarter_bar = score.bar // 4  # only in 4/4 is this a beat
        self.channels = channels
        self.instruments = instruments
        self.names = names
        self.events = [event for parts in channels for event in events_in(parts)]
        self.channel_instruments = [instruments_in(parts) for parts in channels]
        self.labels = number_phrases(channels)

        bent = {event.instrument for event in self.events if event.slides and not event.slides_far}
        self.vibratos = [_vibrato_command(instrument, score.tick, is_bent=number in bent)
                         for number, instrument in enumerate(instruments)]
        self.set_by_channel = self._instruments_set_by_channel()
        self.presets_before: dict[Parts, set[Preset | None]] = {}  # what can be set when a loop with this body starts
        for parts in channels:
            self._follow_presets(parts, self.opening_preset(parts))

    def pitches_of(self, event: Event) -> list[WrittenPitch]:
        return written_pitches(event, self.instruments[event.instrument])

    def manner_of(self, event: Event) -> Manner:
        return Manner(self.pitches_of(event)[0].octave, event.gate)

    def preset_of(self, event: Event) -> Preset:
        """What has to be set for a note: its instrument, and no vibrato if it slides."""
        # AddmusicK plays a slide's $EE too early while vibrato is on.
        return Preset(event.instrument, event.slides_far and self.vibratos[event.instrument] != VIBRATO_OFF)

    def opening_preset(self, parts: Parts) -> Preset | None:
        """What a channel can set before the /, because it's still set when the song comes back there."""
        presets = [self.preset_of(event) for event in events_in(parts)]
        return presets[0] if len(instruments_in(parts)) == 1 and presets[0] == presets[-1] else None

    def _instruments_set_by_channel(self) -> set[int]:
        """The instruments whose octave and q are set at the start of the channel, not by their name.

        Those are in channels that have several instruments, but only ever one octave and q.
        """
        by_channel: set[int] = set()
        by_name: set[int] = set()
        for parts, instruments in zip(self.channels, self.channel_instruments):
            manners = {self.manner_of(event) for event in events_in(parts)}
            if len(instruments) > 1 and len(manners) == 1:
                by_channel |= instruments
            else:
                by_name |= instruments
        return by_channel - by_name

    def _follow_presets(self, parts: Parts, preset: Preset | None) -> None:
        """Fill in `presets_before`. `preset` is what is set before these parts."""
        for part in parts:
            events = events_in((part,))
            after = self.preset_of(events[-1]) if events else preset
            if isinstance(part, Loop):
                for before in [preset, after][:part.times]:
                    self.presets_before.setdefault(part.body, set()).add(before)
                    self._follow_presets(part.body, before)
            preset = after


def _vibrato_command(instrument: Instrument, tick: float, is_bent: bool) -> str:
    """The command that turns an instrument's vibrato on, or off if it has none."""
    if not instrument.vibrato:
        return VIBRATO_STILL if is_bent else VIBRATO_OFF
    hz, cents = instrument.vibrato
    return f"$DE${instrument.wait(tick):02X}${round(256 * hz * tick):02X}${round(2.56 * cents):02X}"
