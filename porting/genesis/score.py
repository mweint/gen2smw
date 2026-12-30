"""Write down what the composer wrote: find the beat, and put the notes on it.

The game rounds every start and end to a video frame, and its clock drifts by up to a frame, so the same bar
comes out a little different each time. Times that are less than a frame apart are the same here. Anything
more is music, and stays.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np

from porting.genesis import vgm
from porting.genesis.drums import Hit
from porting.genesis.instruments import Instrument, Played
from porting.genesis.notes import Note, midi
from porting.genesis.performance import Performance

TICKS = 12  # per sixteenth note
STEP_SECONDS = 0.075, 0.160  # range for a sixteenth: 94 to 200 BPM
BARS = 16, 24  # sixteenths per bar: 4/4 or 6/4
FRAME = vgm.FRAME / vgm.RATE  # seconds
PLACES = 0, 6, 3, 9, 2, 10, 1, 5, 7, 11, 4, 8  # ticks after a sixteenth, plainest first
TRIPLET = 0, 4, 8, 6, 3, 9, 2, 10, 1, 5, 7, 11  # the same, in a triplet
# How much of a note sounds with q0 to q7, in 256ths, from AddmusicK's main.asm
GATES = 0x33, 0x66, 0x80, 0x99, 0xB3, 0xCC, 0xE6, 0xFF
WHOLE = 7  # the gate of a note that isn't cut short
LONGEST = 96  # ticks; AddmusicK splits longer notes
FINE = 3  # ticks; slides start on a 64th note
IN_TUNE = 0.07  # semitones a note may be off
FIRST = 0.010  # seconds; about how late AddmusicK starts the first notes, because it sets up all channels then
SETTLE = 2  # ticks between slides; AddmusicK crashes on a $DD after a one-tick tie

# A gate and a length. 0 is as long as there is room: up to the next note or the end of a bar.
Option = tuple[int, int]
_Written = tuple[float, float, "tuple[Slide, ...]"]  # how many commands it takes, the pitch it starts at, and the rest


@dataclass(frozen=True, order=True)
class Slide:
    at: int  # ticks into the note
    ticks: int  # how long it takes; 0 is a small step within a semitone
    pitch: float  # the semitone it goes to
    early: bool = False  # whether a small step comes so long before the vibrato that it would be heard too late


@dataclass(frozen=True)
class Event:
    """Times are in ticks."""

    start: int
    length: int
    gate: int  # AddmusicK's q: how much of the length sounds
    instrument: int
    pitch: float = 0.0  # semitone
    slides: tuple[Slide, ...] = ()
    lowered: bool = False  # whether it's in a channel where its instrument bends down


@dataclass(frozen=True)
class Score:
    bar: int  # ticks
    bars: int
    tempo: int
    voices: dict[int, list[Event]]

    @property
    def tick(self) -> float:
        """In seconds."""
        return 256 / 500 / (self.tempo + 1)

    @property
    def seconds(self) -> float:
        """Length of one loop."""
        return self.bars * self.bar * self.tick


@dataclass(frozen=True)
class _Bend:
    """How a note's pitch moves, in semitones per tick."""

    path: np.ndarray
    low: np.ndarray  # it may be anywhere from here
    high: np.ndarray  # to here

    def both(self, other: _Bend) -> _Bend | None:
        """What suits this one and another, if anything does."""
        long, short = sorted((self, other), key=lambda bend: -len(bend.path))
        low, high = long.low.copy(), long.high.copy()
        low[:len(short.path)] = np.maximum(low[:len(short.path)], short.low)
        high[:len(short.path)] = np.minimum(high[:len(short.path)], short.high)
        return _Bend(long.path, low, high) if (low <= high).all() else None


@dataclass(frozen=True)
class _Placed:
    """A note that still needs a length. Times are in ticks."""

    voice: int
    start: int
    instrument: int
    pitch: float
    bend: _Bend | None
    room: int  # until the next note
    wanted: float  # how long it should sound
    lasts: float  # until it has faded away
    slides: tuple[Slide, ...] = ()


def write(performance: Performance, played: Played, instruments: list[Instrument]) -> Score:
    everything = [sound for sounds in played.values() for sound, _ in sounds]
    steps = _steps(_starts(everything), performance.seconds)
    tick, end = performance.seconds / steps / TICKS, steps * TICKS
    late = _late(everything, tick * TICKS)
    starts = {voice: np.array([sound.start / vgm.RATE - late[_kind(sound)] for sound, _ in sounds])
              for voice, sounds in played.items()}
    together = np.concatenate([*starts.values()])
    placed = []
    for voice, sounds in played.items():
        at = _placed(starts[voice], together, tick)
        if at[-1] == end:  # belongs to the next loop's first beat
            at, sounds = [0, *at[:-1]], [sounds[-1], *sounds[:-1]]
            if len(at) > 1 and at[1] == 0:
                raise ValueError(f"voice {voice + 1} has two notes on the first beat")
        for start, until, (sound, number) in zip(at, [*at[1:], end], sounds):
            made, room = instruments[number], until - start
            wanted = ((sound.end - sound.start) / vgm.RATE + made.ring + FIRST * (start == 0)) / tick
            pitch, bend = _pitch(sound, made, performance.tuning, tick, room)
            placed.append(_Placed(voice, start, number, pitch, bend, room, wanted, made.lasts(pitch) / tick))
    bar = TICKS * _bar(steps, [(note.voice, note.start // TICKS, note.instrument) for note in placed])
    placed = _bent(placed, bar, [made.wait(tick) for made in instruments])
    voices: dict[int, list[Event]] = {voice: [] for voice in played}
    for note, (length, gate) in zip(placed, _lengths(placed, bar, tick)):
        slides = tuple(slide for slide in note.slides if slide.at <= length - SETTLE)
        voices[note.voice].append(Event(note.start, length, gate, note.instrument, note.pitch, slides))
    return Score(bar, end // bar, round(256 / 500 / tick - 1), voices)


def _starts(sounds: list[Note | Hit]) -> np.ndarray:
    """In seconds."""
    return np.array([sound.start for sound in sounds]) / vgm.RATE


def _steps(starts: np.ndarray, seconds: float) -> int:
    """How many sixteenths the song has."""
    def misfit(steps: int) -> float:
        off = _off(starts, seconds / steps)
        return float(((off - np.median(off)) ** 2).mean())

    return min(range(math.ceil(seconds / STEP_SECONDS[1]), int(seconds / STEP_SECONDS[0]) + 1), key=misfit)


def _kind(sound: Note | Hit) -> int | None:
    """Which drum it is, or None for a note."""
    return sound.drum if isinstance(sound, Hit) else None


def _late(sounds: list[Note | Hit], step: float) -> dict[int | None, float]:
    """How long after the beat notes and each drum usually start, in seconds.

    Drums start a little sooner than notes. One may differ from the others by a frame; more is music.
    """
    def usual(some: list[Note | Hit]) -> float:
        return float(np.median(_off(_starts(some), step))) * step if some else 0.0

    hits = usual([sound for sound in sounds if isinstance(sound, Hit)])
    out = {kind: usual([sound for sound in sounds if _kind(sound) == kind]) for kind in set(map(_kind, sounds))}
    return {kind: late if kind is None else min(max(late, hits - FRAME), hits + FRAME) for kind, late in out.items()}


def _off(starts: np.ndarray, step: float) -> np.ndarray:
    """How far each start is from the nearest sixteenth, in sixteenths."""
    return starts / step - np.round(starts / step)


def _placed(starts: np.ndarray, together: np.ndarray, tick: float) -> list[int]:
    """Put each note of a voice on the plainest tick within a frame, all at once.

    One by one, a hit just before the beat would take the beat from the next. `together` is when the notes
    of all voices start: they show where the beat is around a note, and whether it's in a triplet. Thirds of a
    sixteenth are only plain in a triplet, which takes two notes that far apart that are both near one.
    """
    step, off = tick * TICKS, _off(together, tick * TICKS)
    thirds = together[abs(abs(together / tick % TICKS - 6) - 2) <= 1]
    best: dict[int, tuple[float, list[int]]] = {-1: (0.0, [])}  # last tick used: (cost, all ticks)
    for start in starts:
        apart = abs(thirds - start) / tick
        triplet = start in thirds and ((apart > TICKS / 2) & (apart < TICKS)).any()
        start -= np.median(off[abs(together - start) <= max(BARS) * step]) * step
        reached = {}
        for rank, place in enumerate(TRIPLET if triplet else PLACES):
            for at in (max(int(start / step) + n, 0) * TICKS + place for n in (-1, 0, 1)):
                before = min((known for last, known in best.items() if last < at), default=None)
                if before:
                    miss = abs(start - at * tick)
                    reached[at] = before[0] + miss + rank * FRAME + (miss > FRAME), [*before[1], at]
        best = reached
    return min(best.values())[1]


def _pitch(sound: Note | Hit, made: Instrument, tune: float, tick: float, room: int) -> tuple[float, _Bend | None]:
    """The pitch a sound starts at, and how it bends."""
    if isinstance(sound, Hit):
        return 0.0, None
    # You can't hear a bend after the sound is gone, and the game may set the next note's pitch a frame early.
    until = min(sound.end - vgm.FRAME, sound.start + made.lasts(midi(sound.hz) - tune) * vgm.RATE)
    times, goals = zip(*[(time, _whole(midi(hz) - tune)) for time, hz in sound.pitches
                         if time == sound.start or time < until])
    if np.ptp(goals) <= IN_TUNE:
        return min(goals, key=lambda goal: abs(goal - round(goal))), None
    length = min(room, math.ceil((sound.end - sound.start) / vgm.RATE / tick))
    around = np.arange(length) * tick + np.linspace(-FRAME, FRAME, 9)[:, None]  # up to a frame early or late
    since = (np.array(times) - sound.start) / vgm.RATE
    path = np.array(goals)[np.searchsorted(since, around, "right").clip(1) - 1]
    return goals[0], _Bend(path[4], path.min(axis=0) - IN_TUNE, path.max(axis=0) + IN_TUNE)


def _bent(notes: list[_Placed], bar: int, waits: list[int]) -> list[_Placed]:
    """Write the bends. In every bar that has the same one it's the same, if that doesn't take more commands.

    `waits` is how many ticks each instrument's vibrato waits.
    """
    kinds: dict[tuple[int, int], list[tuple[_Bend, _Written, list[int]]]] = {}
    for i, note in enumerate(notes):
        if note.bend:
            alike, mine = kinds.setdefault((note.start % bar, note.instrument), []), _follow(note.bend)
            for g, (bend, written, group) in enumerate(alike):
                both = bend.both(note.bend)
                if both and (shared := _follow(both))[0] <= max(written[0], mine[0]):
                    alike[g] = both, shared, [*group, i]
                    break
            else:
                alike.append((note.bend, mine, [i]))
    out = list(notes)
    for bend, (_, pitch, slides), group in (group for alike in kinds.values() for group in alike):
        slides = _in_time(bend, pitch, slides, waits[notes[group[0]].instrument])
        for i in group:
            out[i] = replace(notes[i], pitch=pitch, slides=slides)
    return out


def _follow(bend: _Bend) -> _Written:
    lowest = math.floor(bend.path.min())
    return (_small if bend.path.max() <= lowest + 1 else _slides)(bend)


def _in_time(bend: _Bend, pitch: float, slides: tuple[Slide, ...], wait: int) -> tuple[Slide, ...]:
    """Find the small steps that can't wait. With vibrato, AddmusicK only plays them once that has started."""
    out = []
    for slide, end in zip(slides, [*(slide.at for slide in slides[1:]), len(bend.path)]):
        until = slice(slide.at, min(wait + 1, end))
        early = not slide.ticks and bool(((pitch < bend.low) | (pitch > bend.high))[until].any())
        out.append(replace(slide, early=early))
        if early or end > wait:
            pitch = slide.pitch
    return tuple(out)


def _small(bend: _Bend) -> _Written:
    """A bend within a semitone, as few steps as it takes to follow it."""
    end = len(bend.path)
    best: dict[int, _Written] = {0: (0.0, 0.0, ())}
    for until in range(1, end + 1):
        able, low, high = [], -math.inf, math.inf
        for begin in range(until - 1, -1, -1):
            low, high = max(low, bend.low[begin]), min(high, bend.high[begin])
            if low > high:
                break
            before, start, steps = best[begin]
            pitch = _plainest(low, high)
            # Going to another pitch takes a command, and so does going back to the semitone at the end.
            cost = (begin > 0 or pitch % 1 > 0) + (until == end and pitch % 1 > 0)
            cost += 0.4 * (begin % (TICKS // 2) > 0) + (begin % FINE > 0)
            able.append((before + cost, start, (*steps, Slide(begin, 0, pitch))) if begin else (cost, pitch, ()))
        best[until] = min(able, key=lambda option: option[0])
    return best[end]


def _plainest(low: float, high: float) -> float:
    """A pitch from `low` to `high`: a semitone if there is one, or else a sixteenth of one."""
    middle = (low + high) / 2
    return next((near / parts for parts in (1, 16) if low <= (near := round(middle * parts)) / parts <= high), middle)


def _slides(bend: _Bend) -> _Written:
    """A bigger bend, as few slides as it takes to follow it.

    AddmusicK only slides over whole semitones. The rest of the way is a jump when the slide starts.
    """
    time, end = np.arange(len(bend.path)), len(bend.path)
    goals = sorted({goal for pitch in bend.path.tolist() for goal in (pitch, math.floor(pitch), math.ceil(pitch))})
    loose = 0.0
    while True:
        low, high = bend.low - loose, bend.high + loose

        def wrong(line: np.ndarray, begin: int) -> int:
            """The first tick where a line of pitches is wrong."""
            return begin + int(np.append((line < low)[begin:] | (line > high)[begin:], True).argmax())

        # How many commands it takes, how far off it is, where it is, whether it's done, and the slides
        ways = [((pitch % 1 > 0) + 0.0, abs(pitch - bend.path[0]), 0, False, pitch, (pitch,))
                for pitch in goals if low[0] <= pitch <= high[0]]
        known = set()
        heapq.heapify(ways)
        while ways:
            cost, far, at, done, pitch, slides = heapq.heappop(ways)
            if done:
                return cost, slides[0], slides[1:]
            if (at, pitch) in known:
                continue
            known.add((at, pitch))
            until = wrong(np.full(end, pitch), at)
            if until == end:
                off = abs(bend.path - pitch)[at:].sum()
                heapq.heappush(ways, (cost + (pitch % 1 > 0), far + off, end, True, pitch, slides))
            for begin in range(max(at, FINE), until + 1):
                for goal in goals:
                    for ticks in (1, *range(FINE, end - begin + 1, FINE)):
                        whole = math.floor(pitch) - math.floor(goal)
                        after = begin + max(ticks, SETTLE)
                        line = np.where(time < begin, pitch, goal + whole * (1 - (time - begin + 1) / ticks).clip(0))
                        if whole and wrong(line, at) >= min(after, end):
                            off = abs(bend.path - line)[at:after].sum()
                            more = 1 + (goal % 1 != pitch % 1) + 0.4 * (begin % (TICKS // 2) > 0) + (begin % FINE > 0)
                            heapq.heappush(ways, (cost + more, far + off, after, False, goal,
                                                  (*slides, Slide(begin, ticks, goal))))
        loose += IN_TUNE


def _whole(pitch: float) -> float:
    """Round a pitch to its semitone if it's close, or else to a hundredth."""
    return float(round(pitch)) if abs(pitch - round(pitch)) <= IN_TUNE else round(pitch, 2)


def _lengths(notes: list[_Placed], bar: int, tick: float) -> list[tuple[int, int]]:
    """A length and gate for every note, with as few different ones per instrument as possible."""
    groups = _alike(notes, bar, tick)
    out = [(0, 0)] * len(notes)
    for number in {note.instrument for note in notes}:
        left = [(mine, able) for mine, able in groups if notes[mine[0]].instrument == number]
        while left:
            gate, _ = _most_common((gate, 0) for mine, able in left
                                   for gate in {gate for gate, _ in able} for _ in mine)
            now = [(mine, able) for mine, able in left if any(gate == other for other, _ in able)]
            left = [group for group in left if group not in now]
            while now:
                best = _most_common(option for mine, able in now for option in able if option[0] == gate for _ in mine)
                for mine, able in now:
                    if best in able:
                        for i in mine:
                            out[i] = able[best], gate
                now = [(mine, able) for mine, able in now if best not in able]
    return out


def _most_common(options: Iterable[Option]) -> Option:
    """If there's a tie, the highest gate, and the length without a rest after it."""
    votes = Counter(options)
    return max(votes, key=lambda option: (votes[option], option[0], option[1] == 0, option[1]))


def _alike(notes: list[_Placed], bar: int, tick: float) -> list[tuple[list[int], dict[Option, int]]]:
    """Notes that should get the same length, because their bars are the same, and the lengths that suit them all.

    A frame more or less would otherwise hide the repeats.
    """
    bars: dict[tuple[int, int], list[int]] = {}
    for i, note in enumerate(notes):
        bars.setdefault((note.voice, note.start // bar), []).append(i)
    kinds: dict[tuple, list[list[int]]] = {}
    for mine in bars.values():
        what = tuple((notes[i].start % bar, notes[i].instrument, notes[i].pitch, notes[i].slides) for i in mine)
        kinds.setdefault(what, []).append(mine)
    able = [_able(note, bar, tick) for note in notes]
    groups = []
    for left in kinds.values():
        while left:
            shared, together, others = [able[i] for i in left[0]], [left[0]], []
            for mine in left[1:]:
                both = [dict(options.items() & able[i].items()) for options, i in zip(shared, mine)]
                if all(both):
                    shared, together = both, [*together, mine]
                else:
                    others.append(mine)
            groups += [(list(mine), options) for mine, options in zip(zip(*together), shared)]
            left = others
    return groups


def _able(note: _Placed, bar: int, tick: float) -> dict[Option, int]:
    """The plainest lengths that end within a frame of the game's, or else the closest ones."""
    near, wanted = FRAME / tick, min(note.wanted, note.lasts)
    left = bar - note.start % bar
    more = math.ceil(max(wanted - near - left, 0) / bar)  # bars it has to go into
    room = min(note.room, left + more * bar)
    bent = note.slides[-1].at if note.slides else 0
    slid = len(note.slides) == 1 and note.slides[0].ticks and note.slides[0].pitch % 1 == note.pitch % 1

    def sounds(length: int, gate: int) -> float:
        """The gate only counts after the last bend, but a note that slides once is written as one length."""
        tied = 0 if slid and length <= LONGEST else bent
        return min(tied + _sounding(length - tied, gate), note.lasts)

    for step in (TICKS, TICKS // 2, FINE, 1):
        lengths = {n: n for n in range(step - note.start % step, room + 1, step) if n >= bent + SETTLE * (bent > 0)}
        lengths[0] = room
        # A note that rests after a fifth of its length is a shorter note.
        off = {(gate, name): abs(sounds(length, gate) - wanted)
               for gate in range(len(GATES)) for name, length in lengths.items() if gate or bent or not name}
        if min(off.values()) <= near:
            break
    limit = max(near, min(off.values()))
    return {option: lengths[option[1]] for option, error in off.items() if error <= limit}


def _sounding(length: int, gate: int) -> int:
    """Ticks until AddmusicK lets go of a note. It splits long ones, and the gate counts for the last part."""
    last = length if length < 128 else (length - 1) % LONGEST + 1
    return length - last + max(last * GATES[gate] >> 8, 1)


def _bar(steps: int, events: list[tuple[int, int, int]]) -> int:
    """Pick the bar length at which the song repeats itself most."""
    able = [bar for bar in BARS if steps % bar == 0]
    if not able:
        raise ValueError(f"the song is {steps} sixteenths long, which isn't a whole number of 4/4 or 6/4 bars")
    known = set(events)
    return max(able, key=lambda bar: sum((v, s + bar, i) in known for v, s, i in events))
