"""Read the FM notes and their instruments from a log."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise
from typing import NamedTuple

from gen2smw.reading import ym2612
from gen2smw.reading.sn76489 import SquarePatch
from gen2smw.reading.vgm import FRAME, RATE, UNHEARD, Command, Log
from gen2smw.reading.vibrato import Vibrato
from gen2smw.reading.ym2612 import DRUM_VOICE, SPECIAL_VOICE, Patch, Pitch, Speakers


class Before(NamedTuple):
    """An earlier note with the same patch, whose envelopes haven't ended when a note starts. They go on from there."""

    held: float  # seconds
    released: float  # seconds from letting it go until the next note


Pitches = tuple[tuple[int, float], ...]  # (time, Hz) at the start and at each bend
FAR = 5  # semitones that a note slides
LaterVibratos = tuple[tuple[int, Vibrato | None], ...]  # when the game starts or changes one, or None if it stops


@dataclass(frozen=True)
class Note:
    """Times are in log steps."""

    voice: int
    start: int
    end: int  # key off; the sound still fades after this
    pitches: Pitches
    octave: int  # the same pitch sounds different in another octave setting
    patch: Patch
    attenuation: int  # in steps below full volume: 0.75 dB each, or 2 dB on the square-wave chip
    lfo: int  # 8 if on, plus the speed
    speakers: Speakers = Speakers.BOTH
    operator_pitches: tuple[Pitch, ...] = ()  # of operators 1 to 3, if they have their own
    own_vibrato: Vibrato | None = None  # that the game makes from the start; `pitches` don't have it, nor its center
    later_vibratos: LaterVibratos = ()
    strikes_again: bool = False  # an envelope that repeats starts it, not the game, so it isn't on a beat
    before: Before | None = None  # only if you hear the difference
    cut: float = math.inf  # when the next sound in its voice, or the end of the song, cuts off what still rings

    @property
    def hz(self) -> float:
        return self.pitches[0][1]

    @property
    def has_own_vibrato(self) -> bool:
        return self.own_vibrato is not None or bool(self.later_vibratos)

    @property
    def vibrato(self) -> Vibrato | None:
        """The one that the FM chip makes for all its voices."""
        if isinstance(self.patch, SquarePatch) or not self.lfo & 8:
            return None
        speed, depth = self.lfo & 7, ym2612.VIBRATO_DEPTHS[self.patch.vibrato]
        if not depth or speed >= len(ym2612.VIBRATO_SPEEDS):
            return None
        hz = ym2612.VIBRATO_SPEEDS[speed]
        return Vibrato(hz, depth, 0.5 / hz)  # AddmusicK's starts by going up, and this one doesn't

    @property
    def tremolo_hz(self) -> float | None:
        """How fast the chip changes its volume, if it does that slowly enough to hear."""
        speed = self.lfo & 7
        if not self.patch.tremolo or not self.lfo & 8 or speed >= len(ym2612.VIBRATO_SPEEDS):
            return None
        return ym2612.VIBRATO_SPEEDS[speed]

    @property
    def slides_far(self) -> bool:
        """Whether it slides so far that you hear how much faster or slower the chip lets it fade there."""
        pitches = [hz for _, hz in self.pitches]
        return max(pitches) > min(pitches) * 2 ** (FAR / 12)

    def where_it_stays(self) -> Note:
        """The same without bends. If it slides to another octave it's at its median pitch: a lower one fades more slowly."""
        ends = [*(time for time, _ in self.pitches[1:]), self.end]
        lasts = sorted((hz, end - time) for (time, hz), end in zip(self.pitches, ends))
        until = [*accumulate(time for _, time in lasts)]
        median = next(hz for (hz, _), time in zip(lasts, until) if 2 * time >= until[-1])
        octaves = round(math.log2(median / self.hz))
        return replace(self, octave=self.octave + octaves, pitches=((self.start, median if octaves else self.hz),))

    def part(self, start: int, end: int, attenuation: int) -> Note:
        """What it plays between two times, as a note that is let go at its end."""
        pitch = [hz for time, hz in self.pitches if time <= start][-1]
        pitches = (start, pitch), *((time, hz) for time, hz in self.pitches if start < time < end)
        begun = [vibrato for time, vibrato in self.later_vibratos if time <= start]
        own = begun[-1] if begun else self.own_vibrato and self.own_vibrato.after((start - self.start) / RATE)
        later = tuple((time, vibrato) for time, vibrato in self.later_vibratos if start < time < end)
        before = self.before if start == self.start else None
        return replace(self, start=start, end=end, pitches=pitches, attenuation=attenuation, own_vibrato=own,
                       later_vibratos=later, before=before)


def midi(hz: float) -> float:
    """MIDI note number, with a fraction."""
    return 69 + 12 * math.log2(hz / 440)


def frequency(midi_note: float) -> float:
    """The pitch in Hz of a MIDI note number."""
    return 440 * 2 ** ((midi_note - 69) / 12)


def read(log: Log) -> list[Note]:
    """All notes that you can hear: they aren't cut off right away, and they're in a speaker."""
    chip = _Chip(log.speed)
    for command in log.commands:
        chip.run(command)
    chip.stop(log.length)

    heard = []
    next_start: dict[int, int] = {}  # by voice
    for note in sorted(chip.notes, key=lambda note: (note.start, note.voice), reverse=True):
        is_heard = note.speakers and note.attenuation < ym2612.SILENT_ATTENUATION
        if is_heard and next_start.get(note.voice, math.inf) - note.start >= UNHEARD:
            heard.append(note)
        next_start[note.voice] = note.start
    return heard[::-1]


class _Chip:
    """Follows the chip's registers and collects the notes it plays."""

    def __init__(self, speed: float) -> None:
        self.notes: list[Note] = []
        self._speed = speed  # of the chip, compared with an NTSC console's
        self._registers = [0] * 256, [0] * 256  # one list per port
        for registers in self._registers:
            registers[ym2612.PANNING:ym2612.PANNING + 3] = [Speakers.BOTH] * 3  # how the chip starts
        self._lfo = 0
        self._pitch: list[Pitch] = [(0, 0.0)] * 6  # by voice
        self._operator_pitches: list[Pitch] = [(0, 0.0)] * 3  # for SPECIAL_VOICE
        self._is_special = False  # whether it uses them
        self._started = [0] * 6  # each voice's operators that are on, as the bits in KEY
        self._held: dict[int, Note] = {}  # by voice
        self._changed: dict[int, int] = {}  # when a held note's patch was first touched
        self._drums_on = False  # whether voice 6 is playing drums
        self._covered = False  # whether a held note is waiting under them
        self._uncovered_at = -1  # when one last came back

    def run(self, command: Command) -> None:
        time, port, register, value = command
        if register >= ym2612.OPERATOR_REGISTERS.start:
            self._write_to_voice(time, port, register, value)
        elif port == 0:
            self._write_to_chip(time, register, value)

    def stop(self, time: int) -> None:
        for voice in tuple(self._held):
            self._release(voice, time)

    def _write_to_chip(self, time: int, register: int, value: int) -> None:
        """Set a register that isn't for one voice only."""
        match register:
            case ym2612.LFO:
                self._lfo = value
            case ym2612.KEY:
                self._press_or_release(time, value)
            case ym2612.DAC_ON:
                self._switch_drums(time, bool(value & 0x80))
            case ym2612.VOICE_3_MODE:
                self._set_special_mode(time, value & ym2612.BOTH_MODES)

    def _write_to_voice(self, time: int, port: int, register: int, value: int) -> None:
        place = register & 3
        if place == 3:
            return  # not a voice
        voice = place + 3 * port
        registers = self._registers[port]
        if register < ym2612.OPERATOR_REGISTERS.stop:
            value = ym2612.heard_bits(register, value)
        changed = registers[register] != value
        registers[register] = value
        if register == ym2612.PITCH_LOW + place:
            self._set_pitch(time, voice, *self._read_pitch(port, place))
        elif port == 0 and register - ym2612.PITCH_LOW in ym2612.OPERATOR_PLACES:
            self._set_operator_pitch(time, register - ym2612.PITCH_LOW)
        elif changed and register not in ym2612.PITCH_REGISTERS and voice in self._held:
            self._changed.setdefault(voice, time)

    def _read_pitch(self, port: int, place: int) -> Pitch:
        octave, hz = ym2612.read_pitch(self._registers[port], place)
        return octave, hz * self._speed

    def _set_pitch(self, time: int, voice: int, octave: int, hz: float) -> None:
        before = self._own_pitches()
        self._pitch[voice] = octave, hz
        self._check_operator_pitches(time, before)
        note = self._held.get(voice)
        if note and hz != note.pitches[-1][1]:
            self._held[voice] = replace(note, pitches=(*note.pitches, (time, hz)))

    def _set_special_mode(self, time: int, mode: int) -> None:
        if mode == ym2612.TIMED_MODE:
            raise ValueError(f"a timer plays voice 3 at {time / RATE:.2f} s, which isn't supported")
        before = self._own_pitches()
        self._is_special = bool(mode)
        self._check_operator_pitches(time, before)

    def _set_operator_pitch(self, time: int, place: int) -> None:
        before = self._own_pitches()
        operator = ym2612.OPERATOR_PLACES.index(place)
        self._operator_pitches[operator] = self._read_pitch(0, place)
        self._check_operator_pitches(time, before)

    def _own_pitches(self) -> tuple[Pitch, ...]:
        """The pitches of SPECIAL_VOICE's operators, if they aren't all the voice's own."""
        pitches = tuple(self._operator_pitches)
        return pitches if self._is_special and set(pitches) != {self._pitch[SPECIAL_VOICE]} else ()

    def _press_or_release(self, time: int, value: int) -> None:
        place = value & 3
        if place == 3:
            return  # not a voice
        voice = place + 3 * (value >> 2 & 1)
        before, self._started[voice] = self._started[voice], value >> 4
        if voice == DRUM_VOICE and self._drums_on:
            self._covered = bool(self._started[voice])
        elif not self._started[voice]:
            self._release(voice, time)
        elif voice in self._held and before != self._started[voice]:
            self._start_or_stop_some(voice, time, before)
        else:
            self._press(voice, time)

    def _start_or_stop_some(self, voice: int, time: int, before: int) -> None:
        """Change which operators of a held note are on. `before` is which ones were."""
        start = self._held[voice].start
        if time - start < UNHEARD and not before & ~self._started[voice]:
            self._held[voice] = self._new_note(voice, start)  # started one by one
        else:
            self._changed.setdefault(voice, time)

    def _switch_drums(self, time: int, drums_on: bool) -> None:
        """Switch voice 6 between drums and notes."""
        if drums_on and not self._drums_on:
            self._covered = DRUM_VOICE in self._held
            self._release(DRUM_VOICE, time, replaced=True)
        elif self._drums_on and not drums_on and self._covered:
            self._covered = False
            self._uncovered_at = time
            self._press(DRUM_VOICE, time)
        self._drums_on = drums_on

    def _check_operator_pitches(self, time: int, before: tuple[Pitch, ...]) -> None:
        """The operators of a held note can't move to other pitches."""
        if self._own_pitches() != before and SPECIAL_VOICE in self._held:
            self._changed.setdefault(SPECIAL_VOICE, time)

    def _press(self, voice: int, time: int) -> None:
        note = self._new_note(voice, time)
        held = self._held.get(voice)
        if held and (held.patch, held.attenuation, held.speakers) == (note.patch, note.attenuation, note.speakers):
            # Already on: no new attack
            self._changed.pop(voice, None)
            self._held[voice] = replace(held, pitches=held.pitches + note.pitches)
        else:
            # A new patch doesn't restart the note either, but it sounds like it does.
            self._release(voice, time, replaced=True)
            self._held[voice] = note

    def _new_note(self, voice: int, time: int) -> Note:
        """The note the registers describe now."""
        port, place = divmod(voice, 3)
        registers = self._registers[port]
        patch, attenuation = ym2612.read_patch(registers, place, self._started[voice])
        octave, hz = self._pitch[voice]
        operator_pitches = self._own_pitches() if voice == SPECIAL_VOICE else ()
        if operator_pitches:
            patch = replace(patch, apart=ym2612.semitones_apart(operator_pitches, self._pitch[voice]))
        speakers = ym2612.read_speakers(registers[ym2612.PANNING + place])
        return Note(voice, time, time, ((time, hz),), octave, patch, attenuation, self._lfo, speakers, operator_pitches)

    def _release(self, voice: int, time: int, replaced: bool = False) -> None:
        """End a voice's note, if it has one. `replaced` is for when another sound cuts it off."""
        note = self._held.pop(voice, None)
        if not note:
            return
        # Games write the next note's instrument just before they let go of this one. All of it takes them 1.5 ms.
        if time - self._changed.pop(voice, time) >= UNHEARD:
            raise ValueError(f"voice {voice + 1} changes its instrument in the middle of a note, "
                             f"just before {time / RATE:.2f} s, which isn't supported")
        length = time - note.start
        if voice == DRUM_VOICE and note.start == self._uncovered_at and length < FRAME:
            return  # what comes back from under a drum this briefly is the end of a note, not a new one
        if replaced and length < UNHEARD:
            return
        self.notes.append(replace(note, end=time, pitches=_heard(note.pitches, time)))


def _heard(pitches: Pitches, end: int) -> Pitches:
    """Leave out pitches that repeat, are too short to hear, or are already for the next note."""
    start = pitches[0][0]
    pitches = pitches[:1] + tuple(bend for bend in pitches[1:] if bend[0] <= end - UNHEARD)
    heard: list[tuple[int, float]] = []
    for (time, hz), (until, _) in pairwise([*pitches, (end, 0.0)]):
        if until - time < UNHEARD and until != end:
            continue
        if not heard:
            heard.append((start, hz))
        elif hz != heard[-1][1]:
            heard.append((time, hz))
    return tuple(heard)
