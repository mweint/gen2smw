"""Work out what the writer has to know about the whole song before it starts."""

from __future__ import annotations

from collections import Counter
from itertools import accumulate, pairwise
from typing import NamedTuple

from gen2smw.instruments.instrument import Instrument, sample_names
from gen2smw.loops.steps import Loop, Parts, Step, events_in, instruments_in, split_at, steps_in
from gen2smw.reading.vibrato import Vibrato
from gen2smw.reading.ym2612 import Speakers
from gen2smw.score.notation import LONGEST_WAIT, Event, Score, VibratoChange, tick_seconds
from gen2smw.song_file.codes import instrument_codes, pan, slide_command
from gen2smw.song_file.labels import number_phrases
from gen2smw.song_file.note_lengths import has_triplet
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
    vibrato: str | None  # the command for it, which is another one for a slide
    is_whole: bool = True  # whether everything else is still as the instrument's name sets it


class Manner(NamedTuple):
    """How a note is played."""

    octave: int
    gate: int


class NamedSettings(NamedTuple):
    """What an instrument's name sets for the notes after it, or None for what it leaves as it is."""

    octave: int | None = None
    gate: int | None = None
    vibrato: str | None = None  # the command for it
    volume: int | None = None  # also None if all its notes have the same
    restores: bool = True  # whether the envelope is also set back when the first note starts, which takes time


class SongFacts:
    """The song, and what there is to know about all of it. None of this changes while it's written."""

    def __init__(self, score: Score, channels: list[Parts], instruments: list[Instrument], names: list[str]) -> None:
        self.bar, self.beat, self.loop = score.bar, score.beat, score.loop  # ticks
        self.channels = channels
        self.instruments = instruments
        # The ones that are only another name for the same instrument in another tempo end in that.
        self.tempo_endings = [ending for name, tempo in zip(names, score.instrument_tempos)
                              if name.endswith(ending := f"T{tempo}")]
        samples = sample_names(instruments, names)
        self.samples = [*dict.fromkeys(samples)]
        lines = _instrument_lines(instruments, samples)
        self.instrument_lines = [*dict.fromkeys(lines)]
        self.line_numbers = [self.instrument_lines.index(line) for line in lines]  # by instrument
        self.events = [event for parts in channels for event in events_in(parts)]
        self.has_triplets = any(has_triplet(_starts(parts)) for parts in channels)
        # The ones whose name sets their side, because their channel also has notes on another
        self.pans = {number for parts in channels if len(self._sides(parts)) > 1 for number in instruments_in(parts)}
        self.names = self._names_with_sides(names)
        self.labels = number_phrases(channels)
        loop = score.end if score.loop is None else score.loop
        self.intro_paragraphs, self.loop_paragraphs = paragraphs(score, 0, loop), paragraphs(score, loop, score.end)

        self._ticks = [score.tick_of(number) for number in range(len(instruments))]  # in seconds
        self._waits = [*map(Instrument.wait, instruments, self._ticks)]  # until its vibrato starts, in ticks
        self._bent = {event.instrument for event in self.events
                      if event.slides and not event.slides_far and not event.vibrato}
        self.have_vibrato = {event.instrument for event in self.events
                             if {VIBRATO_OFF} != {self.preset_of(event).vibrato, *self.vibrato_changes(event).values()}}
        self.fractions = self._usual_fractions()  # that the instruments' names set
        self.instruments_before = self._instruments_before()  # what one of those sets stays until another sets its own
        self.set_fraction = {number for number, before in enumerate(self.instruments_before)
                             if any(self.fractions[other] for other in (number, *before))}
        self.codes = [*map(instrument_codes, instruments, self._ticks)]
        self.tremolos = [*map(tremolo_command, instruments, self._ticks)]
        self.presets_before: dict[Parts, set[Preset | None]] = {}  # what can be set when a loop with this body starts
        self.volumes_before: dict[Parts, set[int | None]] = {}
        self.vibratos_before: dict[Parts, set[str | None]] = {}  # None if that's not the same each time the song loops
        self.preset_changers: set[Parts] = set()  # what is looped but ends with another preset than it starts with
        for parts in channels:
            intro, loop = self.intro_and_loop(parts)
            vibrato = self._follow(intro, self.opening_preset(parts), None, VIBRATO_OFF)
            is_same = vibrato == self.preset_after(events_in(parts)[-1]).vibrato
            self._follow(loop, self.preset_at_loop(parts), None, vibrato if is_same else None)

    def stops_slides(self, number: int) -> bool:
        """Whether an instrument has to stop the volume slides of the one before it, which v doesn't."""
        slide_before = any(self.instruments[other].slides for other in self.instruments_before[number])
        return slide_before and not self.instruments[number].slides

    def pitches_of(self, event: Event) -> list[WrittenPitch]:
        return written_pitches(event, self.instruments[event.instrument])

    def manner_of(self, event: Event) -> Manner:
        return Manner(self.pitches_of(event)[0].octave, event.gate)

    def preset_of(self, event: Event) -> Preset:
        """What has to be set for a note: its instrument and vibrato."""
        instrument = self.instruments[event.instrument]
        if event.vibrato:
            return Preset(event.instrument, vibrato_command(event.vibrato, event.vibrato.at,
                                                           self._ticks[event.instrument]))
        # AddmusicK plays a slide's $EE too early while vibrato is on.
        is_off = event.slides_far if not event.vibrato_changes else not instrument.vibrato
        return Preset(event.instrument, VIBRATO_OFF if is_off else self._own_vibrato(event.instrument))

    def preset_after(self, event: Event) -> Preset:
        """What is still set after a note."""
        preset = self.preset_of(event)
        *_, vibrato = [preset.vibrato, *self.vibrato_changes(event).values()]
        return Preset(event.instrument, vibrato, is_whole=not self._other_changes(event))

    def commands_within(self, event: Event) -> dict[int, list[str]]:
        """What changes in a note while it's held besides its pitch, by the ticks into it."""
        commands = {at: [command] for at, command in self.vibrato_changes(event).items()}
        for at, others in self._other_changes(event).items():
            commands.setdefault(at, []).extend(others)
        for side in event.sides:
            commands.setdefault(side.at, []).append(pan(side.speakers))
        for swell in event.swells:
            command = f"$E8${swell.ticks:02X}${swell.volume:02X}" if swell.ticks else f"v{swell.volume}"
            commands.setdefault(swell.at, []).append(command)
        return commands

    def vibrato_changes(self, event: Event) -> dict[int, str]:
        """The commands for the changes of its vibrato within a note, and for the same one in another tempo."""
        tick, vibrato = self._ticks[event.instrument], event.vibrato or self.instruments[event.instrument].vibrato
        # AddmusicK counts how long a vibrato waits only once for each note. With another number, it waits again.
        wait = event.vibrato.at if event.vibrato else self._waits[event.instrument]
        if self.preset_of(event).vibrato in (VIBRATO_OFF, VIBRATO_STILL):
            vibrato = None
        changes = {change.at: change for change in event.vibrato_changes}
        ticks = _ticks_within(event)
        commands = {}
        for at in sorted(changes.keys() | ticks.keys()):
            vibrato = changes.get(at, vibrato)
            wait, tick = _wait_in(wait, at, tick, ticks.get(at, tick)), ticks.get(at, tick)
            if vibrato:
                is_off = not vibrato.cents and event.slides_far
                commands[at] = VIBRATO_OFF if is_off else vibrato_command(vibrato, wait, tick)
        return commands

    def _other_changes(self, event: Event) -> dict[int, list[str]]:
        """The commands that go on with a note's tremolo and the slides of its volume in another tempo."""
        instrument, tick = self.instruments[event.instrument], self._ticks[event.instrument]
        wait = _tremolo_wait(instrument, tick)
        commands: dict[int, list[str]] = {}
        seconds = before = 0
        for at, new_tick in _ticks_within(event).items():
            seconds += (at - before) * tick
            wait, tick, before = _wait_in(wait, at, tick, new_tick), new_tick, at
            if instrument.tremolo:
                commands.setdefault(at, []).append(tremolo_command(instrument, tick, wait))
            for slide in instrument.slides[1:]:
                if slide.start <= seconds < slide.start + slide.seconds - tick:
                    left = slide._replace(seconds=slide.start + slide.seconds - seconds)
                    commands.setdefault(at, []).append(slide_command(instrument, left, tick))
        return commands

    def _own_vibrato(self, number: int) -> str:
        """The command that turns an instrument's vibrato on, or off if it has none."""
        instrument, tick = self.instruments[number], self._ticks[number]
        if instrument.vibrato:
            return vibrato_command(instrument.vibrato, self._waits[number], tick)
        return VIBRATO_STILL if number in self._bent else VIBRATO_OFF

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

    def _usual_fractions(self) -> list[int]:
        """How far $EE bends most notes of each instrument that has vibrato, because that isn't around their pitch.

        Notes that can bend down don't count. Those start out all the way up.
        """
        used: list[Counter[int]] = [Counter({0: 0}) for _ in self.instruments]
        for event in self.events:
            if not event.lowered:
                used[event.instrument][self.pitches_of(event)[0].fraction] += 1
        have_vibrato = {event.instrument for event in self.events
                        if event.vibrato or self.instruments[event.instrument].vibrato}
        return [fractions.most_common(1)[0][0] if number in have_vibrato else 0 for number, fractions in enumerate(used)]

    def _instruments_before(self) -> list[set[int]]:
        """The other instruments that come right before each one, also where the song loops."""
        before: list[set[int]] = [set() for _ in self.instruments]
        for parts in self.channels:
            events, looped = events_in(parts), events_in(self.intro_and_loop(parts)[1])
            for event, after in pairwise([*events, *looped[:1]]):
                before[after.instrument].add(event.instrument)
        return [others - {number} for number, others in enumerate(before)]

    def pan_of_channel(self, parts: Parts) -> Speakers:
        """The side that a channel is on from the start, if its instruments' names don't set it."""
        sides = self._sides(parts)
        return next(iter(sides)) if len(sides) == 1 and not instruments_in(parts) <= self.pans else Speakers.BOTH

    def _sides(self, parts: Parts) -> set[Speakers]:
        return {self.instruments[number].speakers for number in instruments_in(parts)}

    def _names_with_sides(self, names: list[str]) -> list[str]:
        """The names, with the side at the end if there are several or if the name sets it."""
        sides: dict[str, set[Speakers]] = {}
        for name, instrument in zip(names, self.instruments):
            sides.setdefault(name, set()).add(instrument.speakers)
        return [name + SIDES[instrument.speakers] if number in self.pans or len(sides[name]) > 1 else name
                for number, (name, instrument) in enumerate(zip(names, self.instruments))]

    def _follow(self, parts: Parts, preset: Preset | None, volume: int | None, vibrato: str | None) -> str | None:
        """Fill in `presets_before` and so on. The others are set before these parts. Returns the vibrato after them."""
        for part in parts:
            events = events_in((part,))
            is_held = isinstance(part, Step) and part.hold and not part.event  # from before the loop point
            last = part.hold.event if is_held else events[-1] if events else None
            before = preset, volume, vibrato
            after = (self.preset_after(last), last.volume_after, self.preset_after(last).vibrato) if last else before
            if isinstance(part, Loop):
                if part.times > 1 and events and after[0] != self.preset_of(events[0]):
                    self.preset_changers.add(part.body)
                for each_turn in [before, after][:part.times]:
                    self.presets_before.setdefault(part.body, set()).add(each_turn[0])
                    self.volumes_before.setdefault(part.body, set()).add(each_turn[1])
                    self.vibratos_before.setdefault(part.body, set()).add(each_turn[2])
                    self._follow(part.body, *each_turn)
            preset, volume, vibrato = after
        return vibrato


def _starts(parts: Parts) -> list[int]:
    """The ticks where a channel's notes start."""
    steps = steps_in(parts)
    ends = accumulate(step.ticks for step in steps)
    return [end - step.ticks for step, end in zip(steps, ends) if step.event]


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


def vibrato_command(vibrato: Vibrato | VibratoChange, wait: int, tick: float) -> str:
    """The command for a vibrato that starts after so many ticks. If it has no depth, it only lets $EE bend a note."""
    if not vibrato.cents:
        return f"$DE${wait:02X}$00$01"
    speed, depth = round(256 * vibrato.hz * tick), round(2.56 * vibrato.cents)
    if depth > DEEPEST:
        depth = DEEPEST if 256 - depth > depth - DEEPEST else WHOLE_SEMITONE
    return f"$DE${wait:02X}${speed:02X}${depth:02X}"


def tremolo_command(instrument: Instrument, tick: float, wait: int | None = None) -> str:
    """The command that turns an instrument's tremolo on, or off if it has none.

    It starts after so many ticks, or as many as it takes from the start of a note.
    """
    if not instrument.tremolo:
        return TREMOLO_OFF
    hz, depth, _ = instrument.tremolo
    wait = _tremolo_wait(instrument, tick) if wait is None else wait
    return f"$E5${wait:02X}${round(256 * hz * tick):02X}${depth:02X}"


def _tremolo_wait(instrument: Instrument, tick: float) -> int:
    """How many ticks it is from the start of a note to the tremolo."""
    return round(instrument.tremolo.wait / tick) + EARLY if instrument.tremolo else 0


def _wait_in(wait: int, at: int, tick: float, new_tick: float) -> int:
    """How many ticks something waits in a note if a tick lasts longer or shorter from some time on.

    What has already started has to keep its number, or AddmusicK waits again.
    """
    return min(at + round((wait - at) * tick / new_tick), LONGEST_WAIT) if at < wait else wait


def _ticks_within(event: Event) -> dict[int, float]:
    """How long a tick is from each change of the tempo within a note on, by the ticks into it."""
    return {change.tick: tick_seconds(change.tempo) for change in event.tempos}
