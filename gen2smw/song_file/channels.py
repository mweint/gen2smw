"""Write the channels, with the phrases that repeat as loops."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace
from itertools import takewhile
from typing import NamedTuple

from gen2smw.loops.steps import Loop, Parts, Step, events_in, instruments_in, loops_in, steps_in, ticks_in
from gen2smw.reading.ym2612 import Speakers
from gen2smw.score.notation import SIXTEENTH, THIRTY_SECOND, Score
from gen2smw.song_file.channel_state import ChannelState
from gen2smw.song_file.codes import pan
from gen2smw.song_file.late_channels import late_channels
from gen2smw.song_file.lines import Lines, put_in_brackets
from gen2smw.song_file.macros import common_settings, definitions, needs_words
from gen2smw.song_file.note_lengths import PLAIN_LENGTHS
from gen2smw.song_file.notes import ALL_THE_WAY_UP, BEND, LEGATO, Named, NoteWriter, move_channel
from gen2smw.song_file.song_facts import NamedSettings, Preset, SongFacts

SPELLED_OUT = 1  # times that an instrument without a name can be set
IS_LATE = "r={} ; a bit late, so that AddmusicK has time to start all notes"


def write_channels(song: SongFacts, score: Score) -> tuple[list[list[str]], dict[str, str]]:
    """The lines of every channel, and what the words in them stand for.

    If every instrument is only set once, its commands are right there, without a name.

    Everything is written twice. The first time only shows which notes come right after an instrument's name. What
    most of those need goes into the name the second time.

    If AddmusicK can't keep up with that, the names do less, and some channels start late if they still have to.
    """
    on_time = [0] * len(song.channels)
    _, after_name = _write_all(song, [NamedSettings()] * len(song.instruments), on_time)
    has_names = needs_words(song) or any(times > SPELLED_OUT for times in Counter(
        named.event.instrument for named in after_name).values())
    settings = common_settings(song, after_name)
    late = late_channels(song, score, _spelled_out(song, settings, on_time))
    if any(late):
        settings = [each._replace(restores=False) for each in settings]
        late = late_channels(song, score, _spelled_out(song, settings, on_time))
    if has_names:
        return _write_all(song, settings, late)[0], definitions(song, settings)
    return _spelled_out(song, settings, late), {}


def _spelled_out(song: SongFacts, settings: list[NamedSettings], late: list[int]) -> list[list[str]]:
    """The lines of every channel, with the commands themselves instead of the words that stand for them."""
    channels, _ = _write_all(song, settings, late)
    words = definitions(song, settings)
    names = re.compile(rf"\b(?:{'|'.join(words)})\b")  # one can come right after a bracket
    return [[names.sub(lambda name: words[name[0]], line) for line in lines] for lines in channels]


def _write_all(song: SongFacts, settings: list[NamedSettings], late: list[int]) -> tuple[list[list[str]], list[Named]]:
    """The lines of every channel, and the notes that come right after an instrument's name.

    `late` is how many ticks each channel starts late.
    """
    written_labels: dict[str, _Needed] = {}
    writers = [_ChannelWriter(song, settings, written_labels, number, late[number])
               for number in range(len(song.channels))]
    channels = [writer.write() for writer in writers]
    return channels, [named for writer in writers for named in writer.notes.named]


class _Needed(NamedTuple):
    """What has to be set before a phrase is played by its number. None is for what it sets itself."""

    preset: Preset | None  # without a vibrato if it sets only that
    volume: int | None


class _ChannelWriter:
    """Writes one channel. `written_labels` is for all channels. It has the phrases that are written so far."""

    def __init__(self, song: SongFacts, settings: list[NamedSettings], written_labels: dict[str, _Needed],
                 number: int, late: int) -> None:
        self.song = song
        self.written_labels = written_labels
        self.number = number
        self.late = late  # ticks
        self.parts = song.channels[number]
        self.state = ChannelState(song, self.parts)
        self.notes = NoteWriter(song, settings, self.state, self.parts)
        self.moved = 0  # how many semitones higher the channel plays right now than it's written

    def write(self) -> list[str]:
        """The / is where the song loops to: on its own after an intro, or else at the end of the opening line."""
        intro, loop = self.song.intro_and_loop(self.parts)
        late = [IS_LATE.format(self.late)] if self.late else []
        lines = [" ".join([self._opening_line(), *(late if not loop else [])]), ""]
        self.paragraphs = self.song.intro_paragraphs
        if intro:
            lines += self._lines(intro, 0)
        if loop:
            slash = " ".join([*([LEGATO] if _turns_on_legato(intro, loop) else []), "/", *self._undo_last_bend(loop),
                              *([move_channel(0)] if _ends_moved(loop) else []), *late])
            if intro:
                lines += ["", slash, ""]
            else:
                lines[0] += f" {slash}"
            self.state.start_song_loop(self.parts)
            self.paragraphs = self.song.loop_paragraphs
            lines += self._lines(loop, 0, is_end=True)
        return lines

    def _undo_last_bend(self, loop: Parts) -> list[str]:
        """What sets the tuning back after the last note of the song, if that doesn't go on at the /.

        When the first channel is at its end, AddmusicK goes back in all of them. So the others can't have a command
        after their last note.
        """
        last = steps_in(loop)[-1]
        return self.notes.set_back(last.event, last.unbend) if last.event and not last.hold else []

    def _opening_line(self) -> str:
        """What only has to be set once."""
        events = events_in(self.parts)
        words = [f"#{self.number}"]
        if self.song.opening_preset(self.parts):
            words.append(self.notes.set_preset(events[0]))
        if (speakers := self.song.pan_of_channel(self.parts)) != Speakers.BOTH:
            words.append(pan(speakers))
        octave = self.song.manner_of(events[0]).octave
        if len(instruments_in(self.parts)) > 1 and not self.state.has_several_octaves and self.state.octave != octave:
            self.state.set_octave(octave)
            words.append(f"o{octave}")
        if not self.state.has_several_gates:
            words += self.notes.gate(events[0])
        if all(event.lowered for event in events):
            words += [BEND, f"$EE${ALL_THE_WAY_UP:02X}"]
        words.append(f"l{PLAIN_LENGTHS[self.notes.default_length]}")
        return " ".join(words)

    def _lines(self, parts: Parts, start: int, is_end: bool = False) -> list[str]:
        """The whole channel, or the body of a loop. `start` is the tick where it begins.

        `is_end` is whether the song goes back to its / after these.
        """
        lines = Lines(self.song, self.paragraphs, start, start + ticks_in(parts))
        parts = self._split_at_bar_lines(parts, start)
        for index, part in enumerate(parts):
            end = start + ticks_in((part,))
            if isinstance(part, Step) and part.is_skip:
                start = end
                continue
            if lines.start_part(part, start, self._is_numbered_bars(part, start, end)):
                self.state.end_line()
            if isinstance(part, Loop):
                if before := self._set_before_loop(part):
                    lines.add_note(before, start, start, silence_after=0)
                after = parts[index + 1:index + 2]
                goes_on = after and isinstance(after[0], Loop) and after[0].moved
                move_back = not goes_on and not (is_end and index == len(parts) - 1)
                lines.add_loop(self._loop(part, start, move_back), start, end, part.is_double)
            elif part.event:
                if index and not lines.words and len(instruments_in((parts[index - 1],))) > 1:
                    self.state.forget_preset()  # after a loop with several, say which of them it is
                is_last, after = is_end and index == len(parts) - 1, parts[index + 1:index + 2]
                next_note = after[0] if after and isinstance(after[0], Step) and after[0].event else None
                lines.add_note(self.notes.note(part, next_note, is_last), start, end, silence_after=_silence(parts[index + 1:]))
            elif part.tempo is not None:
                lines.add_note(f"t{part.tempo}", start, end, silence_after=0)
            elif part.hold:
                lines.add_note(self.notes.held(part), start, end, silence_after=0)
            else:
                rested = lines.take_back_rest()
                if not rested and start % SIXTEENTH == 0 and self._only_delays_a_new_sound(parts[index:index + 2]):
                    lines.add_note(self.notes.set_preset(parts[index + 1].event), start, start, silence_after=0)
                ticks = rested + part.ticks
                lines.add_rest(self.notes.rest(ticks), start, ticks)
            start = end
        lines.end_line(start)
        return lines.finished

    def _only_delays_a_new_sound(self, parts: Parts) -> bool:
        """Whether this is a very short rest before a note with another instrument. The name comes before both."""
        rest, *after = parts
        starts_note = after and isinstance(after[0], Step) and after[0].event
        return bool(rest.ticks < THIRTY_SECOND and starts_note and self.notes.needs_preset(after[0].event))

    def _split_at_bar_lines(self, parts: Parts, start: int) -> Parts:
        """Split every phrase that is repeated across a bar line in two, so that the second starts with the bar.

        The first time that a phrase is written it stays whole, or its number would come right after it.
        """
        split: list[Step | Loop] = []
        written = set(self.written_labels)
        for part in parts:
            ticks = ticks_in((part,))
            left_in_bar = -start % self.song.bar
            is_written = isinstance(part, Loop) and not part.is_double and self.song.labels.get(part.body) in written
            written.update(self.song.labels[loop.body] for loop in loops_in((part,)) if loop.body in self.song.labels)
            if is_written and 0 < left_in_bar < ticks:
                times, more = divmod(left_in_bar, ticks // part.times)
                if not more:
                    split.append(replace(part, times=times))
                    part = replace(part, times=part.times - times)
            split.append(part)
            start += ticks
        return tuple(split)

    def _is_numbered_bars(self, part: Step | Loop, start: int, end: int) -> bool:
        """Whether this plays whole bars by their number. If it's played once, those can lack their first beat."""
        if not isinstance(part, Loop) or self.song.labels.get(part.body) not in self.written_labels:
            return False
        bar, beat = self.song.bar, self.song.beat
        room = beat if part.times == 1 else 1
        return end - start >= bar - beat and start % bar < room and end % bar < room

    def _set_before_loop(self, loop: Loop) -> str:
        """What every turn of a short loop starts with and also ends with. That is written only once, before it."""
        events = events_in(loop.body)
        first_sounds = next((part for part in loop.body if events_in((part,))), None)
        has_label = not loop.is_double and loop.body in self.song.labels
        if has_label or not isinstance(first_sounds, Step) or ticks_in(loop.body) > self.song.bar:
            return ""
        first, last = events[0], events[-1]
        words = []
        is_only = len(instruments_in(loop.body)) == 1 and self.song.preset_of(first) == self.song.preset_after(last)
        if is_only and self.notes.needs_preset(first):
            words.append(self.notes.set_preset(first))
        if self.state.preset == self.song.preset_of(first) and first.volume == last.volume_after:
            words += self.notes.volume(first)
        if first.gate == last.gate:
            words += self.notes.gate(first)
        return " ".join(words)

    def _loop(self, loop: Loop, start: int, move_back: bool) -> list[str]:
        """A loop, or only its number if it's a phrase that is already written.

        That can be higher or lower. `move_back` is whether the channel goes back to normal after it.
        """
        label = None if loop.is_double else self.song.labels.get(loop.body)
        times = str(loop.times) if loop.times > 1 else ""
        if label in self.written_labels:
            words = [*self._move(loop.moved), f"{self._preset_before(loop, label)}({label}){times}"]
            self.state.end_loop(loop.body, is_written_out=False)
            return [" ".join([*words, *(self._move(0) if move_back else [])])]

        self.state.start_loop(loop.body, has_label=label is not None)
        needed = _Needed(self.state.preset, self.state.volume)
        named, new_vibratos = len(self.notes.named), len(self.notes.with_new_vibrato)
        lines = self._lines(loop.body, start)
        if label:
            first = events_in(loop.body)[:1]
            if [one.event for one in self.notes.named[named:named + 1]] == first:
                needed = _Needed(None, None)
            elif self.notes.with_new_vibrato[new_vibratos:new_vibratos + 1] == first:
                needed = needed._replace(preset=needed.preset._replace(vibrato=None))
            self.written_labels[label] = needed
        self.state.end_loop(loop.body, is_written_out=True)
        if len(lines) > 1:
            self.state.end_line()
        if loop.is_double:
            return put_in_brackets(lines, "[[", "]]" + times)
        return put_in_brackets(lines, f"({label})[" if label else "[", "]" + times)

    def _move(self, semitones: int) -> list[str]:
        """The command that plays the channel so much higher than it's written, if it doesn't already."""
        if semitones == self.moved:
            return []
        self.moved = semitones
        return [move_channel(semitones)]

    def _preset_before(self, loop: Loop, label: str) -> str:
        """What has to be written before the number of a phrase, if it needs something else than what is set."""
        needed, first = self.written_labels[label], events_in(loop.body)[:1]
        words = []
        if needed.preset:
            sets_vibrato, now = needed.preset.vibrato is None, self.state.preset
            if needed.preset != (now._replace(vibrato=None) if now and sets_vibrato else now):
                words.append(self.notes.set_preset(first[0], with_vibrato=not sets_vibrato))
        if needed.volume not in (None, self.state.volume):
            words += self.notes.volume(first[0])
        return "".join(word + " " for word in words)


def _silence(parts: Parts) -> int:
    """How many ticks it's silent before anything else comes."""
    return sum(part.ticks for part in takewhile(lambda part: isinstance(part, Step) and not part.event, parts))


def _ends_moved(parts: Parts) -> bool:
    """Whether the last phrase is played higher or lower, with nothing after it."""
    last = parts[-1]
    return isinstance(last, Loop) and (last.moved != 0 or _ends_moved(last.body))


def _turns_on_legato(intro: Parts, loop: Parts) -> bool:
    """Whether legato has to be on where the loop starts, as at its end, and no note before it turns it on."""
    held = next((step.hold for step in steps_in(loop) if step.hold and not step.event), None)
    return held is not None and held.has_legato and not any(step.hold for step in steps_in(intro))
