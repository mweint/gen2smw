"""Write the notes of each channel, with its phrases as loops.

The page follows the music: a line is a bar, and there's an empty line after every four bars. Whole bars
that are played again share a line. A [[ ]] over several lines has its brackets on their own lines. All
other brackets are right next to the notes.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from itertools import chain, pairwise, takewhile

from porting.genesis.folding import NOTES, PHRASE, Loop, Parts, Step, fold, steps_in
from porting.genesis.instruments import HIT_PITCH, Instrument
from porting.genesis.score import LONGEST, TICKS, WHOLE, Event, Score

LETTERS = "c c+ d d+ e f f+ g g+ a a+ b".split()
# Ticks to note lengths, longest first. Each dot adds half of what came before it, so 4.. is 4.^16.
LENGTHS = dict(sorted(((2 * ticks - (ticks >> dots), f"{192 // ticks}{'.' * dots}")
                       for ticks in (192, 96, 48, 24, 12, 6) for dots in range(5) if ticks >> dots >= 6), reverse=True))
THIRDS = {64: "3", 32: "6", 16: "12", 8: "24", 4: "48"}
USUAL = 12, 24, 48  # ticks; the lengths that l can stand for
WIDTH = 130  # characters; a longer bar is split at its middle

Sound = tuple[int, bool]  # an instrument, and whether its vibrato is off for a slide

# AddmusicK only changes the pitch of a note that is playing during a slide or vibrato. A vibrato without any
# depth is enough to let $EE bend it.
STILL = "$DE$00$00$01"
NOW = "$DD$00$01"  # a slide to the same note, for an $EE that comes before the vibrato has started
# $EE only goes up. A semitone down and all the way up again leaves room to go down.
BEND, UNBEND = "bend", "unbend"
TUNINGS = {BEND: "$FA$02$FF $EE$FF", UNBEND: "$FA$02$00 $EE$00"}


class Writer:
    """Only writes the instrument, octave, length and q when they change."""

    def __init__(self, score: Score, instruments: list[Instrument], names: list[str]) -> None:
        self.bar, self.tick, self.instruments, self.names = score.bar, score.tick, instruments, names
        voices = [_lowered(events) for events in score.voices.values()]
        everything = [event for events in voices for event in events]
        self.bent = {event.instrument for event in everything if event.slides and not _slid(event)}
        self.early = any(slide.early for event in everything for slide in event.slides)
        self.channels = fold([_steps(score, events) for events in voices], score.bar)
        self.labels = self._labels()
        self.written: set[Parts] = set()  # the labelled phrases so far
        self.needs: dict[Parts, Sound] = {}  # for phrases that don't set their sound, what it has to be
        self.before: dict[Parts, set[Sound | None]] = {}  # what can be playing when a loop starts
        for parts in self.channels:
            self._follow(parts, self._opening(parts))
        self.sound: Sound | None = None
        self.octave: int | None = None
        self.called = False  # whether a phrase was the last thing, so that > and < are hard to follow
        self.heard: set[int] = set()  # the instruments in this line
        self.unclear = False  # whether the one before, or a phrase, has several
        self.gate, self.usual = WHOLE, USUAL[0]
        self.climbs = self.varies = False  # whether the channel uses more than one octave, and more than one q
        self.kinds = [_played(*parts) for parts in self.channels]
        self.channel = 0
        self.steady = self._steady()  # the instruments that don't need to say their octave and q
        self.settings = dict.fromkeys(range(len(instruments)), (4, WHOLE))  # the octave and q in an instrument's name
        self.named: list[Event] = []  # the notes that come after an instrument's name
        for channel in range(len(self.channels)):
            self.write(channel)
        self.settings = {i: self._setting(i, everything) for i in self.settings}
        self.written.clear()
        self.needs.clear()

    def write(self, channel: int) -> list[str]:
        self.channel, parts = channel, self.channels[channel]
        events = [step.event for step in steps_in(parts) if step.event]
        self.sound, self.octave, self.gate = None, None, WHOLE
        start = [f"#{channel}"]
        if self._opening(parts):
            start.append(self._set(events[0]))
        # Of every note, and every piece of a bend. One that often starts another, like 4 in 4^16, isn't usual.
        lengths = [end - start for event in events
                   for start, end in pairwise([0, *(slide.at for slide in event.slides), event.length])]
        tied = [_written(length).split("^")[0] for length in lengths if "^" in _written(length)]
        self.usual = max(USUAL, key=lambda ticks: lengths.count(ticks) - tied.count(LENGTHS[ticks]))
        self.climbs = len({self._keys(event)[0][0] // 12 for event in events}) > 1
        self.varies = len({event.gate for event in events}) > 1
        if events[0].instrument in self.steady:
            self.octave, self.gate = self.settings[events[0].instrument]
            start.append(self.manner(events[0].instrument))
        if all(event.lowered for event in events):
            start.append(BEND)
        start.append(f"l{LENGTHS[self.usual]}")
        return [" ".join([*start, "/"]), "", *self._lines(parts, 0)]

    def _setting(self, instrument: int, everything: list[Event]) -> tuple[int, int]:
        """The octave and q of most notes that come after its name. If two come as often, all of its notes count."""
        named, played = (list(zip(*((self._keys(event)[0][0] // 12 - 1, event.gate)
                                    for event in events if event.instrument == instrument)))
                         for events in (self.named, everything))
        return tuple(max(dict.fromkeys(some), key=lambda way: (some.count(way), every.count(way)))
                     for some, every in zip(named, played))

    def _steady(self) -> set[int]:
        """The instruments in channels that have several, but only ever one octave and q. The channel says those."""
        steady, not_steady = set(), set()
        for parts, kind in zip(self.channels, self.kinds):
            ways = {(self._keys(step.event)[0][0] // 12, step.event.gate) for step in steps_in(parts) if step.event}
            (steady if len(kind) > 1 and len(ways) == 1 else not_steady).update(kind)
        return steady - not_steady

    def manner(self, instrument: int) -> str:
        """The octave and q an instrument starts with."""
        octave, gate = self.settings[instrument]
        return f"o{octave} q{gate}f"

    def pitch(self, instrument: int) -> str:
        """The vibrato an instrument needs, or that others in its channels leave behind."""
        with_it = set().union(*(kind for kind in self.kinds if instrument in kind))
        return self._vibrato(instrument) if any(self._vibrato(i) != "$DF" for i in with_it) else ""

    def _vibrato(self, instrument: int) -> str:
        """Vibrato on ($DE) or off ($DF)."""
        made = self.instruments[instrument]
        if not made.vibrato:
            return STILL if instrument in self.bent else "$DF"
        hz, cents = made.vibrato
        return f"$DE${made.wait(self.tick):02X}${round(256 * hz * self.tick):02X}${round(2.56 * cents):02X}"

    def _labels(self) -> dict[Parts, str]:
        """Number the phrases by channel: 00, 01, 02 in channel 0, 10, 11, 12 in channel 1."""
        used = [[loop.body for loop in _loops_in(parts) if not loop.double and (
                    loop.phrase or sum(bool(step.event) for step in steps_in(loop.body)) >= NOTES)]
                for parts in self.channels]
        count, new = Counter(chain(*used)), []
        for bodies in used:
            new.append([body for body in dict.fromkeys(bodies) if count[body] > 1 and body not in chain(*new)])
        digits = 1 if max(map(len, new)) <= 10 else 2
        return {body: f"{channel}{i:0{digits}}" for channel, bodies in enumerate(new) for i, body in enumerate(bodies)}

    def _follow(self, parts: Parts, sound: Sound | None) -> None:
        for part in parts:
            if isinstance(part, Loop):
                for start in [sound, self._last(part.body, sound)][:part.times]:
                    self.before.setdefault(part.body, set()).add(start)
                    self._follow(part.body, start)
            sound = self._last((part,), sound)

    def _opening(self, parts: Parts) -> Sound | None:
        """The sound to set before the /, if it's still the same when the song comes back there."""
        sounds = [self._sound(step.event) for step in steps_in(parts) if step.event]
        return sounds[0] if len({instrument for instrument, _ in sounds}) == 1 and sounds[0] == sounds[-1] else None

    def _last(self, parts: Parts, sound: Sound | None) -> Sound | None:
        """The sound that is set after some parts."""
        events = [step.event for step in steps_in(parts) if step.event]
        return self._sound(events[-1]) if events else sound

    def _sound(self, event: Event) -> Sound:
        """AddmusicK plays a slide's $EE too early while vibrato is on."""
        return event.instrument, _slid(event) and self._vibrato(event.instrument) != "$DF"

    def _set(self, event: Event) -> str:
        """The instrument's name, which also sets its octave and q, or only its vibrato."""
        sound = self._sound(event)
        before, self.sound = self.sound, sound
        if before and before[0] == sound[0] and before != sound:
            return "$DF" if sound[1] else self._vibrato(sound[0])
        self.named.append(event)
        self.called = False
        if sound[0] not in self.steady:
            self.octave, self.gate = self.settings[sound[0]]
        return self.names[sound[0]] + " $DF" * sound[1]

    def _lines(self, parts: Parts, start: int) -> list[str]:
        """`start` is the tick where the parts begin."""
        lines: list[str] = []
        end = start + sum(step.ticks for step in steps_in(parts))
        words: list[tuple[int, str]] = []  # and the tick where each starts
        at = line = start  # `line` is where the current line begins
        rest, calls = 0, False  # how much the last word rests, and whether it plays whole bars
        stays = 0  # until when the rest after a note stays on its line
        full = 0  # when the bar is full that a loop ended in

        def new_line() -> None:
            nonlocal rest, calls, line
            if words:
                lines.extend(_split(words, words[0][0], at))
            words.clear()
            rest, calls, line = 0, False, at
            self.unclear = len(self.heard) > 1
            self.heard.clear()

        parts = self._at_bars(parts, start)
        for i, part in enumerate(parts):
            ticks = sum(step.ticks for step in steps_in((part,)))
            four, call = PHRASE * self.bar, self._plays_bars(part, at, at + ticks)
            together = calls and call and at // four == line // four
            silent = rest and rest % self.bar == 0 and isinstance(part, Step) and not part.event and ticks == self.bar
            if at // self.bar > line // self.bar and not together and not silent and at >= max(stays, full):
                # A loop or a note can go past the end of the four.
                ended = at // four > line // four and at % four < self.bar // 4 and end - start > four
                called = calls
                new_line()
                lines += [""] if ended and not (called and call) else []
            if isinstance(part, Loop):
                text = self._loop(part, at)
                if len(text) > 1 and text[0] != "[[" and words and at % self.bar:  # finish the bar on this line
                    text[0] = " ".join([*(word for _, word in words), text[0]])
                    words.clear()
                if len(text) > 1:
                    new_line()
                    lines += text
                else:
                    words.append((at, text[0]))
                if (at + ticks) % self.bar >= self.bar // 4 and not part.double:  # it ended in a bar: finish that here
                    if not words:
                        words.append((at + ticks - self.bar, lines.pop()))
                    line, full = at + ticks, at + ticks + -(at + ticks) % self.bar
                rest = 0
            elif part.event:
                if not words and i and len(_played(parts[i - 1])) > 1:
                    self.sound = None  # say which it is
                words.append((at, self._note(part)))
                rest = 0
                after = at + ticks + _rests(parts[i + 1:])
                stays = after if after - at < 2 * ticks and (at + ticks) // self.bar == at // self.bar else 0
            else:
                if rest:
                    words.pop()
                rest += part.ticks
                bars, left = divmod(rest, self.bar)
                words.append((at, "r" + (self._length(rest) if left else "^".join([self._length(self.bar)] * bars))))
            calls = call
            at += ticks
        new_line()
        return lines

    def _at_bars(self, parts: Parts, at: int) -> Parts:
        """Count what repeats inside a bar up to the end of that bar, and then from there."""
        out: list[Step | Loop] = []
        for part in parts:
            ticks, room = sum(step.ticks for step in steps_in((part,))), -at % self.bar
            if isinstance(part, Loop) and part.body in self.labels and 0 < room < ticks:
                times, left = divmod(room, ticks // part.times)
                split = [times, part.times - times] if times and not left else [part.times]
                out += [replace(part, times=times) for times in split]
            else:
                out.append(part)
            at += ticks
        return tuple(out)

    def _plays_bars(self, part: Step | Loop, start: int, end: int) -> bool:
        """Whether this plays whole bars by their number. The first can lack its first beat."""
        return (isinstance(part, Loop) and part.body in self.written and end - start >= self.bar * 3 // 4
                and max(start % self.bar, end % self.bar) < (self.bar // 4 if part.times == 1 else 1))

    def _loop(self, loop: Loop, at: int) -> list[str]:
        times = str(loop.times) if loop.times > 1 else ""
        last, label = self._last(loop.body, self.sound), "" if loop.double else self.labels.get(loop.body, "")
        first = next(step.event for step in steps_in(loop.body) if step.event) if label else None
        if loop.body in self.written and label:
            name = self._set(first) + " " if self.needs.get(loop.body, self.sound) != self.sound else ""
            self.sound = last
            self.unclear = len(_played(loop)) > 1
            self.heard |= _played(loop)
            self._after(loop)
            return [f"{name}({label}){times}"]
        if label:
            self.written.add(loop.body)
            # Say these at the start, because the phrase is also played from elsewhere.
            self.unclear = True
            self.octave = None if self.climbs else self.octave
            self.gate = None if self.varies else self.gate
        gates = [step.event.gate for step in steps_in(loop.body) if step.event]
        if gates and gates[0] != gates[-1]:
            self.gate = None  # say what it is again after the last note of the loop
        before = self.before[loop.body]
        if label and len(before) > 1 and self.sound == self._sound(first):
            self.needs[loop.body] = self.sound
        else:
            self.sound = next(iter(before)) if len(before) == 1 else None
        lines = self._lines(loop.body, at)
        self.sound, self.unclear = last, False
        self.heard |= _played(loop)
        opening, closing = ("[[", "]]") if loop.double else (f"({label})[" if label else "[", "]")
        if len(lines) > 1 and (loop.double or lines[0] == "[["):
            lines.insert(0, opening)
        else:
            lines[0] = opening + " " * lines[0].startswith(("[", "(")) + lines[0]
        if len(lines) > 1 and (loop.double or lines[-1].startswith("]]")):
            lines.append(closing + times)
        else:
            lines[-1] += " " * lines[-1].endswith("]") + closing + times
        if label:
            self._after(loop)
        return lines

    def _after(self, loop: Loop) -> None:
        """Say the octave of a melody again after a phrase, and whatever isn't what was played last."""
        events = [step.event for step in steps_in(loop.body) if step.event]
        heard, self.called = events[-1], True
        tune = self.climbs and len({event.pitch for event in events}) > 1
        if tune or self.octave != self._keys(heard)[-1][0] // 12 - 1:
            self.octave = None
        if self.gate != heard.gate:
            self.gate = None

    def _note(self, step: Step) -> str:
        """A note with its bends. $EE adds a fraction of a semitone, and $DD slides over whole ones."""
        words, event = [], step.event
        sound = self._sound(event)
        several, drum = len(self.kinds[self.channel]) > 1, self.instruments[event.instrument].pitch is not None
        if sound != self.sound or several and drum and self.unclear:
            words.append(self._set(event))
        self.unclear = False
        self.heard.add(event.instrument)
        if step.bend:
            words.append(BEND)
        if event.gate != self.gate:
            words.append(f"q{event.gate}f")
            self.gate = event.gate
        ends = [slide.at for slide in event.slides] + [event.length]
        keys, usual = self._keys(event), 255 if event.lowered else 0
        key, fine = keys[0]
        if fine != usual:
            words.append(f"$EE${fine:02X}")
        # A $DD waits from the start of the note or tie before it, so that has to be written as one length.
        # An $EE counts right away, so then the $DD can't wait.
        waits = _slid(event) and ends[1] <= LONGEST and keys[1][1] == fine
        words.append(self._letter(key) + (_one(ends[1]) if waits else self._length(ends[0])))
        for i, (slide, end, (key, fraction)) in enumerate(zip(event.slides, ends[1:], keys[1:])):
            if fraction != fine:
                words.append(f"$EE${fraction:02X}")
            fine = fraction
            if not slide.ticks and not slide.early:
                words.append(f"^{self._length(end - slide.at)}")
                continue
            if i or not waits:
                words.append(f"^{_one(min(end - slide.at, LONGEST))}")
            delay = 0 if i or not waits else slide.at
            command = NOW if slide.early else f"$DD${delay:02X}${slide.ticks:02X}"
            words.append(command + self._letter(key, slide=True))
            if end - slide.at > LONGEST:
                words.append(f"^{self._length(end - slide.at - LONGEST)}")
        if fine != usual:
            words.append(f"$EE${usual:02X}")
        if step.unbend:
            words.append(UNBEND)
        return " ".join(words)

    def _keys(self, event: Event) -> list[tuple[int, int]]:
        """The note to write, and how many 256ths of a semitone it is above that, for each of its pitches."""
        made = self.instruments[event.instrument]
        if made.pitch is not None:
            return [(HIT_PITCH + made.raised, 0)]
        if _slid(event):
            return [(math.floor(pitch) + made.raised, round(pitch % 1 * 256)) for pitch in _pitches(event)]
        key = math.ceil(_highest(event)) - 1 if event.lowered else math.floor(_lowest(event))
        return [(key + event.lowered + made.raised, min(round((pitch - key) * 256), 255)) for pitch in _pitches(event)]

    def _letter(self, key: int, slide: bool = False) -> str:
        """The note's name, and its octave if that changes. A slide can't go to an o."""
        octave = key // 12 - 1
        shift = octave - (self.octave or 0)
        self.octave, called, self.called = octave, self.called, False
        if (abs(shift) > 1 or called and shift) and not slide:
            return f"o{octave} {LETTERS[key % 12]}"
        return "<" * -shift + ">" * shift + LETTERS[key % 12]

    def _length(self, ticks: int) -> str:
        return "" if ticks == self.usual else _written(ticks)


def _split(words: list[tuple[int, str]], start: int, end: int) -> list[str]:
    """The words of a bar as one line, or more if it's too long."""
    line, middle = " ".join(word for _, word in words), (start + end) // 2
    first, second = [word for word in words if word[0] < middle], [word for word in words if word[0] >= middle]
    if len(line) <= WIDTH or not first or not second:
        return [line]
    return _split(first, start, middle) + _split(second, middle, end)


def _lowered(events: list[Event]) -> list[Event]:
    """A channel's notes, with those of the instruments marked that bend down from a semitone."""
    slid = {event.instrument for event in events if _slid(event)}
    falling = {event.instrument for event in events
               if event.slides and _highest(event) == math.floor(_lowest(event)) + 1} - slid
    return [replace(event, lowered=event.instrument in falling) for event in events]


def _steps(score: Score, events: list[Event]) -> list[Step]:
    """A channel's notes and rests. Rests are split into sixteenths, so that loops can start and end in them."""
    steps: list[Step] = []
    at, before, rested = 0, events[-1], True

    def rest(until: int) -> None:
        nonlocal at, rested
        while at < until:
            whole = at % score.bar == 0 and until - at >= score.bar
            part = score.bar if whole else min(TICKS - at % TICKS, until - at)
            joined = rested and at % score.bar and not whole  # a rest on the bar line starts a new line
            steps.append(Step(part, None, 1, 0 if joined else 1))
            at, rested = at + part, True

    for event, after in zip(events, [*events[1:], events[0]]):
        rest(event.start)
        size = 1 + (event.instrument != before.instrument) + (event.gate != before.gate) + len(event.slides)
        steps.append(Step(event.length, replace(event, start=0), size, size,
                          event.lowered and not before.lowered, event.lowered and not after.lowered))
        at, before, rested = at + event.length, event, False
    rest(score.bar * score.bars)
    return steps


def _rests(parts: Parts) -> int:
    """How many ticks it's silent before anything else comes."""
    return sum(part.ticks for part in takewhile(lambda part: isinstance(part, Step) and not part.event, parts))


def _one(ticks: int) -> str:
    """A length without ties."""
    return LENGTHS.get(ticks) or THIRDS.get(ticks) or f"={ticks}"


def _written(ticks: int) -> str:
    """A length as notes, or in ticks if it's off the beat."""
    if ticks in THIRDS:
        return THIRDS[ticks]
    if ticks % min(LENGTHS) and ticks % min(THIRDS):
        return f"={ticks}"
    if third := {1: 4, 2: 8}.get(ticks % 3):
        return f"{_written(ticks - third)}^{THIRDS[third]}"
    out = []
    while ticks:
        part = next(n for n in LENGTHS if n <= ticks)
        out.append(LENGTHS[part])
        ticks -= part
    return "^".join(out)


def _played(*parts: Step | Loop) -> set[int]:
    """The instruments in some parts."""
    return {step.event.instrument for step in steps_in(parts) if step.event}


def _slid(event: Event) -> bool:
    """Whether it slides over whole semitones."""
    return any(slide.ticks for slide in event.slides)


def _pitches(event: Event) -> list[float]:
    return [event.pitch, *(slide.pitch for slide in event.slides)]


def _lowest(event: Event) -> float:
    return min(_pitches(event))


def _highest(event: Event) -> float:
    return max(_pitches(event))


def _loops_in(parts: Parts) -> Iterator[Loop]:
    for part in parts:
        if isinstance(part, Loop):
            yield part
            yield from _loops_in(part.body)
