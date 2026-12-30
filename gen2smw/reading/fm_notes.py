"""Read the FM notes and their instruments from a log."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from itertools import accumulate, pairwise, product
from typing import NamedTuple

from gen2smw.reading import ym2612
from gen2smw.reading.held_sound import (
    SAME_APART,
    Change,
    LaterVibratos,
    Sides,
    State,
    Volumes,
    chip_vibrato,
    is_like,
    is_too_fast,
    moved_pitch,
    playable_lfo,
    read_held_sound,
)
from gen2smw.reading.sn76489 import SquarePatch
from gen2smw.reading.vgm import RATE, UNHEARD, Command, Log
from gen2smw.reading.vibrato import Vibrato
from gen2smw.reading.ym2612 import DRUM_VOICE, SPECIAL_VOICE, Patch, Pitch, Speakers

PART_VOICES = 10, 11, 12  # for operators of SPECIAL_VOICE that play notes of their own, after those of both chips


class Before(NamedTuple):
    """An earlier note whose envelopes haven't ended when a note starts. They go on from there."""

    held: float  # seconds
    released: float  # seconds from letting it go until the next note
    patch: Patch | None = None  # if it isn't the note's
    earlier: Before | None = None  # what was before that one, if it gets loud so slowly that you hear that too

    @property
    def notes(self) -> tuple[Before, ...]:
        """All of them, the first one first."""
        return *(self.earlier.notes if self.earlier else ()), self


Pitches = tuple[tuple[int, float], ...]  # (time, Hz) at the start and at each bend
FAR = 5  # semitones that a note slides


@dataclass(frozen=True)
class Note:
    """Times are in log steps."""

    voice: int
    start: int
    end: int  # key off; the sound still fades after this
    pitches: Pitches
    octave: int  # the same pitch sounds different in another octave setting
    patch: Patch
    attenuation: int  # at its loudest, in steps below full volume: 0.75 dB each, or 2 dB on the square-wave chip
    lfo: int  # 8 if on, plus the speed
    speakers: Speakers = Speakers.BOTH  # at the start
    operator_pitches: tuple[Pitch, ...] = ()  # of operators 1 to 3, or of all if a timer makes the note's pitch
    # That the game makes from the start, or the chip if it changes later. `pitches` don't have it, nor its center.
    own_vibrato: Vibrato | None = None
    later_vibratos: LaterVibratos = ()
    volumes: Volumes = ()  # if the game changes that during the note; the first is at the start
    sides: Sides = ()  # the same for the speakers
    changes: tuple[Change, ...] = ()  # of its instrument
    since: int = 0  # how long the key was already on at the start, if you only hear the note from there
    strikes_again: bool = False  # an envelope that repeats starts it, not the game, so it isn't on a beat
    before: Before | None = None  # only if you hear the difference
    cut: float = math.inf  # when the next sound in its voice, or the end of the song, cuts off what still rings

    @property
    def hz(self) -> float:
        return self.pitches[0][1]

    @property
    def instruments(self) -> tuple[Change, ...]:
        """The one it starts with, and those after it."""
        if self.changes and not self.changes[0].after:
            return self.changes
        return Change(0, self.patch, self.lfo, self.operator_pitches), *self.changes

    @property
    def has_own_vibrato(self) -> bool:
        return self.own_vibrato is not None or bool(self.later_vibratos)

    @property
    def vibrato(self) -> Vibrato | None:
        """The one that the FM chip makes for the whole note."""
        is_square = isinstance(self.patch, SquarePatch)
        return None if is_square or self.has_own_vibrato else chip_vibrato(self.patch, self.lfo)

    @property
    def tremolo_hz(self) -> float | None:
        """How fast the chip changes its volume, if it does that slowly enough to hear."""
        sound = self.instruments[-1]
        speed = sound.lfo & 7
        if not sound.patch.tremolo or not sound.lfo & ym2612.LFO_ON or speed >= len(ym2612.VIBRATO_SPEEDS):
            return None
        return ym2612.VIBRATO_SPEEDS[speed]

    @property
    def last_change(self) -> int:
        """Log steps until its tone stays the same, or 0 if the game doesn't change that."""
        changes = [now.after for before, now in pairwise(self.instruments)
                   if now.struck or now._replace(after=0, softer=0) != before._replace(after=0, softer=0, struck=0)]
        return max(changes[-1] - self.since, 0) if changes else 0

    @property
    def slides_far(self) -> bool:
        """Whether it slides so far that you hear how much faster or slower the chip lets it fade there."""
        pitches = [hz for _, hz in self.pitches]
        return max(pitches) > min(pitches) * 2 ** (FAR / 12)

    def without(self, *settings: str) -> Note:
        """The same without the chip's own vibrato or tremolo, or both."""
        nothing = dict.fromkeys(settings, 0)
        return replace(self, patch=replace(self.patch, **nothing), changes=tuple(
            change._replace(patch=replace(change.patch, **nothing)) for change in self.changes))

    def with_changes_of(self, other: Note) -> Note:
        """The same with everything that changes in the instrument of another note."""
        times = self.hz / other.hz
        return replace(self, changes=tuple(change._replace(operator_pitches=_moved(change.operator_pitches, times))
                                           for change in other.changes))

    def where_it_stays(self) -> Note:
        """The same without bends. If it slides to another octave it's at its median pitch: a lower one fades more slowly."""
        ends = [*(time for time, _ in self.pitches[1:]), self.end]
        lasts = sorted((hz, end - time) for (time, hz), end in zip(self.pitches, ends))
        until = [*accumulate(time for _, time in lasts)]
        median = next(hz for (hz, _), time in zip(lasts, until) if 2 * time >= until[-1])
        octaves = round(math.log2(median / self.hz))
        if not octaves:
            return replace(self, pitches=((self.start, self.hz),))
        times = median / self.hz
        moved = replace(self, octave=self.octave + octaves, pitches=((self.start, median),),
                        operator_pitches=_moved(self.operator_pitches, times))
        return moved.with_changes_of(self)

    def part(self, start: int, end: int, attenuation: int) -> Note:
        """What it plays between two times, as a note that starts and is let go then."""
        pitch = [hz for time, hz in self.pitches if time <= start][-1]
        pitches = (start, pitch), *((time, hz) for time, hz in self.pitches if start < time < end)
        begun = [vibrato for time, vibrato in self.later_vibratos if time <= start]
        own = begun[-1] if begun else self.own_vibrato and self.own_vibrato.after((start - self.start) / RATE)
        later = tuple((time, vibrato) for time, vibrato in self.later_vibratos if start < time < end)
        before = self.before if start == self.start else None
        volumes = _between(self.volumes or ((0, 0),), start - self.start, end - self.start)
        sides = _between(self.sides or ((0, self.speakers),), start - self.start, end - self.start)
        softer = min(steps for _, steps in volumes)
        return replace(self, start=start, end=end, pitches=pitches, attenuation=attenuation + softer, own_vibrato=own,
                       later_vibratos=later, before=before,
                       volumes=tuple((time, steps - softer) for time, steps in volumes) if len(volumes) > 1 else (),
                       speakers=sides[0][1], sides=sides if len(sides) > 1 else ())

    def held_on(self, start: int, end: int) -> Note:
        """What it plays between two times, as a note that goes on from what it has played before."""
        since = self.since + start - self.start
        return replace(self.part(start, end, self.attenuation), since=since, before=self.before,
                       changes=tuple(change for change in self.changes if change.after < since + end - start))


def _moved(pitches: tuple[Pitch, ...], times: float) -> tuple[Pitch, ...]:
    return tuple(moved_pitch(pitch, times) for pitch in pitches)


def _between(values: Volumes | Sides, start: int, end: int) -> Volumes | Sides:
    """What a note's volumes or sides are from one time after its start to another."""
    first = [value for time, value in values if time <= start][-1]
    return (0, first), *((time - start, value) for time, value in values if start < time < end)


def midi(hz: float) -> float:
    """MIDI note number, with a fraction."""
    return 69 + 12 * math.log2(hz / 440)


def frequency(midi_note: float) -> float:
    """The pitch in Hz of a MIDI note number."""
    return 440 * 2 ** ((midi_note - 69) / 12)


def read(log: Log) -> list[Note]:
    """All notes that you can hear: they aren't cut off right away, and they're in a speaker."""
    chip = _Chip(log.speed, log.frame)
    for command in log.commands:
        chip.run(command)
    chip.stop(log.length)

    heard = []
    next_start: dict[int, int] = {}  # by voice
    for note in sorted(chip.notes(), key=lambda note: (note.start, note.voice), reverse=True):
        is_heard = note.speakers and note.attenuation < ym2612.SILENT_ATTENUATION
        if is_heard and next_start.get(note.voice, math.inf) - note.start >= UNHEARD:
            heard.append(note)
        next_start[note.voice] = note.start
    return _with_usual_lfos(heard[::-1])


def _with_usual_lfos(notes: list[Note]) -> list[Note]:
    """The same notes, with the most common LFO for their instrument unless you can hear the difference."""
    times: dict[Patch, Counter[int]] = {}
    for note in notes:
        times.setdefault(note.patch, Counter())[note.lfo] += 1
    usual: dict[tuple[Patch, int], int] = {}
    for patch, lfos in times.items():
        for lfo, _ in lfos.most_common():
            usual[patch, lfo] = next((other for other in lfos if usual.get((patch, other)) == other
                                      and is_like(patch, lfo, other)), lfo)
    return [replace(note, lfo=usual[note.patch, note.lfo]) for note in notes]


@dataclass
class _Held:
    """A note that the key is on for."""

    start: int
    pitches: list[tuple[int, Pitch]]
    states: list[State]
    touched: int | None = None  # when the game started to change the registers, if they aren't in `states` yet
    last_touched: int = 0
    struck: int = 0  # the operators that it has started again since then


@dataclass
class _Voice:
    """One of the chip's voices, or some operators of SPECIAL_VOICE as if they were a voice of their own."""

    number: int
    operators: tuple[int, ...] = tuple(range(4))
    started: int = 0  # the operators that are on, as the bits in KEY
    held: _Held | None = None
    notes: list[Note] = field(default_factory=list)
    silenced: int | None = None  # when the game cut off what still rings of the last one
    is_timed: bool = False  # whether a timer starts it

    @property
    def bits(self) -> int:
        """Its operators as the bits in KEY."""
        return sum(1 << operator for operator in self.operators)


class _Chip:
    """Follows the chip's registers and collects the notes it plays."""

    def __init__(self, speed: float, frame: int) -> None:
        self._speed = speed  # of the chip, compared with an NTSC console's
        self._frame = frame  # how long the game's are, in log steps
        self._registers = [0] * 256, [0] * 256  # one list per port
        for registers in self._registers:
            registers[ym2612.PANNING:ym2612.PANNING + 3] = [Speakers.BOTH] * 3  # how the chip starts
        octave, hz = ym2612.read_pitch(self._registers[0], 0)
        places = *product(range(2), range(3)), *((0, place) for place in ym2612.OPERATOR_PLACES)
        self._pitches = dict.fromkeys(places, (octave, hz * speed))
        self._voices = [_Voice(number) for number in range(6)]
        # The operators of SPECIAL_VOICE that can play notes of their own, in any algorithm
        self._parts = [_Voice(SPECIAL_VOICE, operators) for operators in
                       dict.fromkeys(part for parts in ym2612.APART.values() for part in parts)]
        self._slower_lfo = 0  # the last one that wasn't too fast to hear as vibrato
        self._drums_on = False  # whether voice 6 is playing drums
        self._covered = False  # whether a held note is waiting under them
        self._uncovered_at = -1  # when one last came back

    def notes(self) -> list[Note]:
        """All notes so far. Those of SPECIAL_VOICE whose operators play several at once are as many."""
        notes = [note for voice in self._voices for note in voice.notes]
        apart = [note for note in self._voices[SPECIAL_VOICE].notes if _plays_several(note)]
        starts = [note.start - note.since for note in self._voices[SPECIAL_VOICE].notes]
        for whole in apart:
            notes.remove(whole)
            next_start = min((start for start in starts if start > whole.start), default=math.inf)
            for voice, operators in zip((SPECIAL_VOICE, *PART_VOICES), reversed(ym2612.APART[whole.patch.algorithm])):
                part = next(part for part in self._parts if part.operators == operators)
                notes += [replace(note, voice=voice, cut=min(note.cut, next_start)) for note in part.notes
                          if whole.start - whole.since <= note.start < whole.end]
        return notes

    def run(self, command: Command) -> None:
        time, port, register, value = command
        if register >= ym2612.OPERATOR_REGISTERS.start:
            self._write_to_voice(time, port, register, value)
        elif port == 0:
            self._write_to_chip(time, register, value)

    def stop(self, time: int) -> None:
        for voice in (*self._voices, *self._parts):
            self._release(voice, time)
            self._cut_off(voice, time)

    def _write_to_chip(self, time: int, register: int, value: int) -> None:
        """Set a register that isn't for one voice only."""
        match register:
            case ym2612.LFO:
                self._write(time, [*self._voices, *self._parts], 0, register, value)
                self._slower_lfo = self._slower_lfo if is_too_fast(value) else value
            case ym2612.KEY:
                self._press_or_release(time, value)
            case ym2612.DAC_ON:
                self._switch_drums(time, bool(value & 0x80))
            case ym2612.VOICE_3_MODE | ym2612.TIMER_HIGH | ym2612.TIMER_LOW:
                self._write(time, self._at(0, SPECIAL_VOICE), 0, register, value)
                self._follow_pitches(time, self._at(0, SPECIAL_VOICE))
                self._start_or_stop_timer(time)

    def _write_to_voice(self, time: int, port: int, register: int, value: int) -> None:
        place = register & 3
        if place == 3:
            return  # not a voice
        if register in ym2612.PITCH_REGISTERS:
            self._registers[port][register] = value
            self._set_pitch(time, port, register - ym2612.PITCH_LOW)
            return
        if register < ym2612.OPERATOR_REGISTERS.stop:
            value = ym2612.heard_bits(register, value)
        voices = self._at(port, place)
        self._write(time, voices, port, register, value)
        for voice in voices:
            self._check_if_cut_off(voice, time)

    def _at(self, port: int, place: int) -> list[_Voice]:
        """The voice at a place on a port. SPECIAL_VOICE is also several, for some of its operators each."""
        voice = self._voices[place + 3 * port]
        return [voice, *self._parts] if voice.number == SPECIAL_VOICE else [voice]

    def _write(self, time: int, voices: list[_Voice], port: int, register: int, value: int) -> None:
        """Set a register that changes the sound of these voices."""
        if self._registers[port][register] != value:
            for voice in voices:
                self._touch(voice, time)
            self._registers[port][register] = value

    def _set_pitch(self, time: int, port: int, place: int) -> None:
        """Set what a voice or an operator of SPECIAL_VOICE plays. The high register only counts with the low one."""
        if (port, place) not in self._pitches:
            return
        octave, hz = ym2612.read_pitch(self._registers[port], place)
        pitch, voices = (octave, hz * self._speed), self._at(port, min(place, SPECIAL_VOICE))
        if pitch != self._pitches[port, place]:
            for voice in voices:
                if self._is_special(voice):
                    self._touch(voice, time)
            self._pitches[port, place] = pitch
            self._follow_pitches(time, voices)

    def _follow_pitches(self, time: int, voices: list[_Voice]) -> None:
        """Bend the notes of some voices to what they play now."""
        for voice in voices:
            if voice.held and self._pitch(voice) != voice.held.pitches[-1][1]:
                voice.held.pitches.append((time, self._pitch(voice)))

    def _is_special(self, voice: _Voice) -> bool:
        """Whether its operators have their own pitches."""
        return voice.number == SPECIAL_VOICE and bool(self._registers[0][ym2612.VOICE_3_MODE] & ym2612.BOTH_MODES)

    def _pitch(self, voice: _Voice) -> Pitch:
        """The pitch that you hear: that of the last operator that isn't only a modulator."""
        port, place = divmod(voice.number, 3)
        if voice.is_timed:
            octave, _ = self._pitches[port, place]
            return octave, ym2612.read_timer(self._registers[0]) * self._speed
        heard = self._heard_operators(voice, voice.started)
        return self._operator_pitch(voice, heard[-1] if heard else voice.operators[-1])

    def _operator_pitch(self, voice: _Voice, operator: int) -> Pitch:
        port, place = divmod(voice.number, 3)
        has_own = self._is_special(voice) and operator < len(ym2612.OPERATOR_PLACES)
        return self._pitches[port, ym2612.OPERATOR_PLACES[operator] if has_own else place]

    def _heard_operators(self, voice: _Voice, started: int) -> list[int]:
        """The operators that aren't only modulators, of those with these bits in KEY."""
        port, place = divmod(voice.number, 3)
        algorithm = self._registers[port][ym2612.ALGORITHM + place] & 7
        return [operator for operator in ym2612.CARRIERS[algorithm] if started >> operator & 1]

    def _own_pitches(self, voice: _Voice) -> tuple[Pitch, ...]:
        """The pitches of the operators as in Note, if they aren't all the voice's."""
        if voice.is_timed:
            return tuple(self._operator_pitch(voice, operator) for operator in voice.operators)
        pitch = self._pitch(voice)
        pitches = tuple(self._operator_pitch(voice, operator) if voice.started >> operator & 1 else pitch
                        for operator in range(len(ym2612.OPERATOR_PLACES)))
        return pitches if set(pitches) != {pitch} else ()

    def _press_or_release(self, time: int, value: int) -> None:
        place = value & 3
        if place == 3:
            return  # not a voice
        port = value >> 2 & 1
        for voice in self._at(port, place):
            started = value >> 4 & voice.bits
            if voice.number == DRUM_VOICE and self._drums_on:
                voice.started, self._covered = started, bool(started)
            elif not self._heard_operators(voice, started):
                if not voice.is_timed:
                    self._release(voice, time)
                voice.started = started
            elif not voice.held or voice.is_timed:
                self._release(voice, time)
                voice.started, voice.is_timed = started, False
                self._press(voice, time)
            elif started != voice.started:  # if it's the same, that does nothing
                self._touch(voice, time)
                voice.held.struck |= started & ~voice.started
                voice.started = started
        self._start_or_stop_timer(time)

    def _start_or_stop_timer(self, time: int) -> None:
        """Start or end a note that a timer plays on SPECIAL_VOICE. It doesn't do anything while a key is on."""
        voice, mode = self._voices[SPECIAL_VOICE], self._registers[0][ym2612.VOICE_3_MODE]
        is_timed = mode & ym2612.BOTH_MODES == ym2612.TIMED_MODE and bool(mode & ym2612.TIMER_ON) and not voice.started
        if is_timed != voice.is_timed:
            self._release(voice, time)
            voice.is_timed = is_timed
            if is_timed:
                self._press(voice, time)

    def _switch_drums(self, time: int, drums_on: bool) -> None:
        """Switch voice 6 between drums and notes."""
        voice = self._voices[DRUM_VOICE]
        if drums_on and not self._drums_on:
            self._covered = voice.held is not None
            self._release(voice, time, replaced=True)
        elif self._drums_on and not drums_on and self._covered:
            self._covered = False
            self._uncovered_at = time
            self._press(voice, time)
        self._drums_on = drums_on

    def _press(self, voice: _Voice, time: int) -> None:
        self._cut_off(voice, time)
        voice.held = _Held(time, [(time, self._pitch(voice))], [])
        voice.held.states.append(self._state(voice, time))

    def _state(self, voice: _Voice, time: int) -> State:
        """How a held voice sounds with what the registers are now."""
        port, place = divmod(voice.number, 3)
        registers = self._registers[port]
        patch, attenuation = ym2612.read_patch(registers, place, ym2612.ALL_ON if voice.is_timed else voice.started)
        # A timer only makes the note's pitch. The operators don't follow that when it bends.
        pitch = voice.held.pitches[0][1] if voice.is_timed else self._pitch(voice)
        operator_pitches = self._own_pitches(voice)
        if operator_pitches:
            patch = replace(patch, apart=ym2612.semitones_apart(operator_pitches, pitch))
        speakers = ym2612.read_speakers(registers[ym2612.PANNING + place])
        lfo = playable_lfo(patch, self._registers[0][ym2612.LFO], self._slower_lfo)
        return State(time, patch, attenuation, lfo, speakers, pitch[1], operator_pitches, voice.held.struck)

    def _touch(self, voice: _Voice, time: int) -> None:
        """Get ready to change a register of a voice. Call this before.

        Games write one register after another, so what is only there for a moment doesn't count.
        """
        held = voice.held
        if held:
            self._settle(voice, time)
            held.touched = time if held.touched is None else held.touched
            held.last_touched = time

    def _settle(self, voice: _Voice, time: int) -> None:
        """Keep how a held voice sounds if that has been the same for long enough to hear it."""
        held = voice.held
        if held.touched is not None and time - held.last_touched >= UNHEARD:
            held.states.append(self._state(voice, held.touched))
            held.touched, held.struck = None, 0

    def _release(self, voice: _Voice, time: int, replaced: bool = False) -> None:
        """End a voice's note, if it has one. `replaced` is for when another sound cuts it off."""
        if not voice.held:
            return
        self._settle(voice, time)  # or else it's for the next note
        held, voice.held = voice.held, None
        length = time - held.start
        if voice.number == DRUM_VOICE and held.start == self._uncovered_at and length < self._frame:
            return  # what comes back from under a drum this briefly is the end of a note, not a new one
        if not (replaced and length < UNHEARD):
            voice.notes.append(_note(voice.number, held, time))

    def _check_if_cut_off(self, voice: _Voice, time: int) -> None:
        """Notice when the game silences what still rings of a voice's last note."""
        if voice.held or not voice.notes:
            return
        port, place = divmod(voice.number, 3)
        registers, patch = self._registers[port], voice.notes[-1].patch
        is_silent = not ym2612.read_speakers(registers[ym2612.PANNING + place]) or all(
            ym2612.is_cut_off(registers, place, operator, patch) for operator in ym2612.CARRIERS[patch.algorithm])
        if not is_silent:
            self._cut_off(voice, time)
        elif voice.silenced is None:
            voice.silenced = time

    def _cut_off(self, voice: _Voice, time: int) -> None:
        """End what still rings of a voice's last note if the game has silenced it for a while."""
        if voice.silenced is not None and time - voice.silenced >= UNHEARD:
            voice.notes[-1] = replace(voice.notes[-1], cut=min(voice.notes[-1].cut, voice.silenced))
        voice.silenced = None


def _note(voice: int, held: _Held, end: int) -> Note:
    """What a voice has played until some time."""
    sound = read_held_sound(held.states, end)
    (_, (octave, hz)), *later = _heard(held.pitches, end)
    begun = [pitch for time, pitch in later if time <= sound.start]
    octave, hz = begun[-1] if begun else (octave, hz)
    pitches = (sound.start, hz), *((time, hz) for time, (_, hz) in later if sound.start < time < sound.end)
    return Note(voice, pitches=pitches, octave=octave, **sound._asdict(), cut=sound.end if sound.end < end else math.inf)


def _plays_several(note: Note) -> bool:
    """Whether the operators of SPECIAL_VOICE play several notes: they start or bend one by one."""
    states = [(note.patch, note.operator_pitches), *((change.patch, change.operator_pitches) for change in note.changes)]
    if note.patch.is_timed or note.patch.algorithm not in ym2612.APART or not any(pitches for _, pitches in states):
        return False
    heard = ym2612.CARRIERS[note.patch.algorithm]
    if any(change.struck >> operator & 1 for change in note.changes for operator in heard):
        return True
    each = [[(bool(patch.operators[operator]), (*patch.apart, 0.0, 0.0, 0.0, 0.0)[operator] if patch.apart else 0.0)
             for operator in heard] for patch, _ in states]
    return any(one[0] != other[0] or abs(one[1] - other[1]) > SAME_APART
               for before, after in pairwise(each) for one, other in zip(before, after))


def _heard(pitches: list[tuple[int, Pitch]], end: int) -> list[tuple[int, Pitch]]:
    """Leave out pitches that repeat, are too short to hear, or are already for the next note."""
    start = pitches[0][0]
    pitches = pitches[:1] + [bend for bend in pitches[1:] if bend[0] <= end - UNHEARD]
    heard: list[tuple[int, Pitch]] = []
    for (time, pitch), (until, _) in pairwise([*pitches, (end, (0, 0.0))]):
        if until - time < UNHEARD and until != end:
            continue
        if not heard:
            heard.append((start, pitch))
        elif pitch[1] != heard[-1][1][1]:
            heard.append((time, pitch))
    return heard
