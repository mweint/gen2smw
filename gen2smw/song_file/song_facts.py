"""Work out what the writer has to know about the whole song before it starts."""

from __future__ import annotations

from collections import Counter
from itertools import pairwise
from typing import NamedTuple

from gen2smw.instruments.instrument import Instrument, sample_names
from gen2smw.loops.steps import Loop, Parts, events_in, instruments_in, split_at
from gen2smw.reading.vibrato import Vibrato
from gen2smw.reading.ym2612 import Speakers
from gen2smw.score.notation import Event, Score, VibratoChange, tick_seconds
from gen2smw.song_file.codes import instrument_codes
from gen2smw.song_file.labels import number_phrases
from gen2smw.song_file.paragraphs import paragraphs
from gen2smw.song_file.pitches import WrittenPitch, written_pitches

VIBRATO_OFF, TREMOLO_OFF = "$DF", "$FD"
# AddmusicK only changes the pitch of a note that is playing during a slide or vibrato. A vibrato without any
# depth is enough to let $EE bend it.
VIBRATO_STILL = "$DE$00$00$01"
DEEPEST = 0xF0  # for $DE, in 256ths of a semitone
WHOLE_SEMITONE = 0xF1  # what it also takes
EARLY = 1  # ticks that AddmusicK starts a tremolo too soon
SIDES = {Speakers.BOTH: "", Speakers.LEFT: "L", Speakers.RIGHT: "R"}  # for the instruments' names


class Preset(NamedTuple):
    """What a channel is set to play with."""

    instrument: int
    vibrato: str  # the command for it, which is another one for a slide or in another tempo


class Manner(NamedTuple):
    """How a note is played."""

    octave: int
    gate: int

    def __str__(self) -> str:
        return f"o{self.octave} q{self.gate}f"


class SongFacts:
    """The song, and what there is to know about all of it. None of this changes while it's written."""

    def __init__(self, score: Score, channels: list[Parts], instruments: list[Instrument], names: list[str]) -> None:
        self.bar, self.beat, self.loop = score.bar, score.beat, score.loop  # ticks
        self.channels = channels
        self.instruments = instruments
        self.names = [name + SIDES[instrument.speakers] for name, instrument in zip(names, instruments)]
        samples = sample_names(instruments, names)
        self.samples = [*dict.fromkeys(samples)]
        lines = _instrument_lines(instruments, samples)
        self.instrument_lines = [*dict.fromkeys(lines)]
        self.line_numbers = [self.instrument_lines.index(line) for line in lines]  # by instrument
        self.events = [event for parts in channels for event in events_in(parts)]
        self.channel_instruments = [instruments_in(parts) for parts in channels]
        self.labels = number_phrases(channels)
        loop = score.end if score.loop is None else score.loop
        self.intro_paragraphs, self.loop_paragraphs = paragraphs(score, 0, loop), paragraphs(score, loop, score.end)

        self._tempo = score.tempo
        self._bent = {event.instrument for event in self.events if event.slides and not event.slides_far}
        self.vibratos = self._usual_vibratos()  # that the instruments' names set
        self.have_vibrato = {event.instrument for event in self.events
                             if {VIBRATO_OFF} != {self.vibratos[event.instrument], self.preset_of(event).vibrato,
                                                  *self.vibrato_changes(event)}}
        self.fractions = self._usual_fractions()  # that the instruments' names set
        self.set_fraction = self._instruments_that_set_fraction()
        self.codes = [instrument_codes(instrument, score.tick, self._is_near_release(number))
                      for number, instrument in enumerate(instruments)]
        self.tremolos = [_tremolo_command(instrument, score.tick) for instrument in instruments]
        self.set_by_channel = self._instruments_set_by_channel()
        self.presets_before: dict[Parts, set[Preset | None]] = {}  # what can be set when a loop with this body starts
        self.preset_changers: set[Parts] = set()  # what is looped but ends with another preset than it starts with
        for parts in channels:
            intro, loop = self.intro_and_loop(parts)
            self._follow_presets(intro, self.opening_preset(parts))
            self._follow_presets(loop, self.preset_at_loop(parts))

    def in_same_channels(self, number: int) -> set[int]:
        """This instrument and all others in its channels. What one sets there stays until another sets its own."""
        return set().union(*(channel for channel in self.channel_instruments if number in channel))

    def _is_near_release(self, number: int) -> bool:
        """Whether an instrument with a release is in the same channels."""
        return any(self.instruments[neighbor].release for neighbor in self.in_same_channels(number))

    def pitches_of(self, event: Event) -> list[WrittenPitch]:
        return written_pitches(event, self.instruments[event.instrument])

    def manner_of(self, event: Event) -> Manner:
        return Manner(self.pitches_of(event)[0].octave, event.gate)

    def preset_of(self, event: Event) -> Preset:
        """What has to be set for a note: its instrument and vibrato."""
        instrument = self.instruments[event.instrument]
        if event.vibrato:
            return Preset(event.instrument, _vibrato_command(event.vibrato, event.vibrato.at, self._tick_in(event.tempo)))
        # AddmusicK plays a slide's $EE too early while vibrato is on.
        is_off = event.slides_far if not event.vibrato_changes else not instrument.vibrato
        return Preset(event.instrument, VIBRATO_OFF if is_off else self._own_vibrato(event.instrument, event.tempo))

    def preset_after(self, event: Event) -> Preset:
        """What is still set after a note."""
        preset = self.preset_of(event)
        changes = self.vibrato_changes(event)
        return preset._replace(vibrato=changes[-1]) if changes else preset

    def vibrato_changes(self, event: Event) -> list[str]:
        """The commands for the changes of its vibrato within a note."""
        tick = self._tick_in(event.tempo)
        # AddmusicK counts how long a vibrato waits only once for each note. With another number, it waits again.
        wait = event.vibrato.at if event.vibrato else self.instruments[event.instrument].wait(tick)
        return [VIBRATO_OFF if not change.cents and event.slides_far else _vibrato_command(change, wait, tick)
                for change in event.vibrato_changes]

    def _own_vibrato(self, number: int, tempo: int | None) -> str:
        """The command that turns an instrument's vibrato on, or off if it has none."""
        instrument, tick = self.instruments[number], self._tick_in(tempo)
        if instrument.vibrato:
            return _vibrato_command(instrument.vibrato, instrument.wait(tick), tick)
        return VIBRATO_STILL if number in self._bent else VIBRATO_OFF

    def _tick_in(self, tempo: int | None) -> float:
        """How long one is in some tempo, or in the song's first one, in seconds."""
        return tick_seconds(self._tempo if tempo is None else tempo)

    def intro_and_loop(self, parts: Parts) -> tuple[Parts, Parts]:
        """What a channel plays before the / and after it. A song that ends is all intro."""
        return (parts, ()) if self.loop is None else split_at(self.loop, parts)

    def opening_preset(self, parts: Parts) -> Preset | None:
        """What a channel can set before its first note. If the song comes back to there, that has to be right again."""
        first_sounds = next(events for part in parts if (events := events_in((part,))))
        first = self.preset_of(first_sounds[0])
        is_only = len(instruments_in(parts)) == 1
        if self.loop == 0:
            is_right = is_only and first == self.preset_after(events_in(parts)[-1])
        else:
            is_in_intro = bool(events_in(self.intro_and_loop(parts)[0]))
            is_right = is_only or is_in_intro and first == self.preset_after(first_sounds[-1])
        return first if is_right else None

    def preset_at_loop(self, parts: Parts) -> Preset | None:
        """What is set at the /, if it's the same after the intro and after the loop, and the channel's only one."""
        if len(instruments_in(parts)) > 1:
            return None
        intro = events_in(self.intro_and_loop(parts)[0])
        after_intro = self.preset_after(intro[-1]) if intro else self.opening_preset(parts)
        return after_intro if after_intro == self.preset_after(events_in(parts)[-1]) else None

    def _usual_vibratos(self) -> list[str]:
        """Each instrument's own vibrato, or another one that most of its notes wait for.

        If the song changes its tempo, it's the command for the one that most of its notes are in.
        """
        waited_for: list[Counter[str]] = [Counter() for _ in self.instruments]
        tempos: list[Counter[int | None]] = [Counter() for _ in self.instruments]
        for event in self.events:
            waited_for[event.instrument][self.preset_of(event).vibrato] += bool(event.vibrato)
            tempos[event.instrument][event.tempo] += event.tempo is not None
        notes = Counter(event.instrument for event in self.events)
        usual = []
        for number, (commands, in_tempos) in enumerate(zip(waited_for, tempos)):
            command, times = commands.most_common(1)[0] if commands else ("", 0)
            tempo = in_tempos.most_common(1)[0][0] if in_tempos else None
            usual.append(command if 2 * times > notes[number] else self._own_vibrato(number, tempo))
        return usual

    def _usual_fractions(self) -> list[int]:
        """How far $EE bends most notes of each instrument whose vibrato isn't around the pitch of its notes, or 0."""
        used: list[Counter[int]] = [Counter() for _ in self.instruments]
        for event in self.events:
            used[event.instrument][self.pitches_of(event)[0].fraction] += 1
        return [fractions.most_common(1)[0][0] if instrument.fraction and fractions else 0
                for instrument, fractions in zip(self.instruments, used)]

    def _instruments_that_set_fraction(self) -> set[int]:
        """The instruments with an $EE of their own, and those that come right after one of them."""
        tuned = {number for number, fraction in enumerate(self.fractions) if fraction}
        after = set(tuned)
        for parts in self.channels:
            events, looped = events_in(parts), events_in(self.intro_and_loop(parts)[1])
            after |= {event.instrument for before, event in pairwise([*events, *looped[:1]])
                      if before.instrument in tuned}
        return after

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
            after = self.preset_after(events[-1]) if events else preset
            if isinstance(part, Loop):
                if part.times > 1 and events and after != self.preset_of(events[0]):
                    self.preset_changers.add(part.body)
                for before in [preset, after][:part.times]:
                    self.presets_before.setdefault(part.body, set()).add(before)
                    self._follow_presets(part.body, before)
            preset = after


def _instrument_lines(instruments: list[Instrument], samples: list[str]) -> list[str]:
    """Each instrument's sample with its envelope and tuning. Those that only differ in volume have the same."""
    width = max(map(len, samples)) + len('".brr"')
    lines = []
    for instrument, sample in zip(instruments, samples):
        attack, sustain = instrument.sample.envelope.registers
        file = f'"{sample}.brr"'
        lines.append(f"{file:<{width}} ${attack:02X} ${sustain:02X} $B8 ${instrument.multiplier >> 8:02X} "
                     f"${instrument.multiplier & 255:02X}")
    return lines


def _vibrato_command(vibrato: Vibrato | VibratoChange, wait: int, tick: float) -> str:
    """The command for a vibrato that starts after so many ticks. If it has no depth, it only lets $EE bend a note."""
    if not vibrato.cents:
        return f"$DE${wait:02X}$00$01"
    speed, depth = round(256 * vibrato.hz * tick), round(2.56 * vibrato.cents)
    if depth > DEEPEST:
        depth = DEEPEST if 256 - depth > depth - DEEPEST else WHOLE_SEMITONE
    return f"$DE${wait:02X}${speed:02X}${depth:02X}"


def _tremolo_command(instrument: Instrument, tick: float) -> str:
    """The command that turns an instrument's tremolo on, or off if it has none."""
    if not instrument.tremolo:
        return TREMOLO_OFF
    hz, depth, wait = instrument.tremolo
    return f"$E5${round(wait / tick) + EARLY:02X}${round(256 * hz * tick):02X}${depth:02X}"
