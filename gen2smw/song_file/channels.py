"""Write the channels, with the phrases that repeat as loops."""

from __future__ import annotations

from dataclasses import replace
from itertools import takewhile

from gen2smw.loops.steps import Loop, Parts, Step, events_in, instruments_in, ticks_in
from gen2smw.score.notation import FULL_GATE, Event
from gen2smw.song_file.channel_state import ChannelState
from gen2smw.song_file.lines import Lines, put_in_brackets
from gen2smw.song_file.macros import common_manners
from gen2smw.song_file.note_lengths import PLAIN_LENGTHS
from gen2smw.song_file.notes import BEND, NoteWriter
from gen2smw.song_file.song_facts import Manner, Preset, SongFacts


def write_channels(song: SongFacts) -> tuple[list[list[str]], list[Manner]]:
    """The lines of every channel, and the octave and q that each instrument's name sets.

    Everything is written twice. The first time only shows which notes come right after an instrument's name. What
    most of those need goes into the name the second time.
    """
    any_manner = Manner(4, FULL_GATE)
    _, named = _write_all(song, [any_manner] * len(song.instruments))
    manners = common_manners(song, named)
    channels, _ = _write_all(song, manners)
    return channels, manners


def _write_all(song: SongFacts, manners: list[Manner]) -> tuple[list[list[str]], list[Event]]:
    """The lines of every channel, and the notes that come right after an instrument's name."""
    written_labels: dict[str, Preset | None] = {}
    writers = [_ChannelWriter(song, manners, written_labels, number) for number in range(len(song.channels))]
    channels = [writer.write() for writer in writers]
    return channels, [event for writer in writers for event in writer.notes.named]


class _ChannelWriter:
    """Writes one channel.

    `written_labels` is for all channels. It has the phrases that are written so far, each with the preset that has to
    be set before it's played by its number, or None if the phrase sets that itself.
    """

    def __init__(self, song: SongFacts, manners: list[Manner], written_labels: dict[str, Preset | None],
                 number: int) -> None:
        self.song = song
        self.manners = manners
        self.written_labels = written_labels
        self.number = number
        self.parts = song.channels[number]
        self.state = ChannelState(song, self.parts)
        self.notes = NoteWriter(song, manners, self.state, self.parts)

    def write(self) -> list[str]:
        return [self._opening_line(), "", *self._lines(self.parts, 0)]

    def _opening_line(self) -> str:
        """What only has to be set once, up to the / where the song comes back to."""
        events = events_in(self.parts)
        words = [f"#{self.number}"]
        if self.song.opening_preset(self.parts):
            words.append(self.notes.set_preset(events[0]))
        if events[0].instrument in self.song.set_by_channel:
            manner = self.manners[events[0].instrument]
            self.state.set_manner(manner)
            words.append(str(manner))
        if all(event.lowered for event in events):
            words.append(BEND)
        words += [f"l{PLAIN_LENGTHS[self.notes.default_length]}", "/"]
        return " ".join(words)

    def _lines(self, parts: Parts, start: int) -> list[str]:
        """The whole channel, or the body of a loop. `start` is the tick where it begins."""
        lines = Lines(self.song, start, start + ticks_in(parts))
        parts = self._split_at_bar_lines(parts, start)
        for index, part in enumerate(parts):
            end = start + ticks_in((part,))
            if lines.start_part(part, start, self._is_numbered_bars(part, start, end)):
                self.state.end_line()
            if isinstance(part, Loop):
                lines.add_loop(self._loop(part, start), start, end, part.is_double)
            elif part.event:
                if index and not lines.words and len(instruments_in((parts[index - 1],))) > 1:
                    self.state.forget_preset()  # after a loop with several, say which of them it is
                lines.add_note(self.notes.note(part), start, end, silence_after=_silence(parts[index + 1:]))
            else:
                ticks = lines.take_back_rest() + part.ticks
                lines.add_rest(self.notes.rest(ticks), start, ticks)
            start = end
        lines.end_line(start)
        return lines.finished

    def _split_at_bar_lines(self, parts: Parts, start: int) -> Parts:
        """Split every phrase that is repeated across a bar line in two, so that the second starts with the bar."""
        split: list[Step | Loop] = []
        for part in parts:
            ticks = ticks_in((part,))
            left_in_bar = -start % self.song.bar
            if isinstance(part, Loop) and part.body in self.song.labels and 0 < left_in_bar < ticks:
                times, more = divmod(left_in_bar, ticks // part.times)
                if not more:
                    split.append(replace(part, times=times))
                    part = replace(part, times=part.times - times)
            split.append(part)
            start += ticks
        return tuple(split)

    def _is_numbered_bars(self, part: Step | Loop, start: int, end: int) -> bool:
        """Whether this plays whole bars by their number. If it's played once, those can lack their first quarter."""
        if not isinstance(part, Loop) or self.song.labels.get(part.body) not in self.written_labels:
            return False
        bar, quarter_bar = self.song.bar, self.song.quarter_bar
        room = quarter_bar if part.times == 1 else 1
        return end - start >= bar - quarter_bar and start % bar < room and end % bar < room

    def _loop(self, loop: Loop, start: int) -> list[str]:
        """A loop, or only its number if it's a phrase that is already written."""
        label = None if loop.is_double else self.song.labels.get(loop.body)
        times = str(loop.times) if loop.times > 1 else ""
        if label in self.written_labels:
            text = f"{self._preset_before(loop, label)}({label}){times}"
            self.state.end_loop(loop.body, has_label=True, is_written_out=False)
            return [text]

        self.state.start_loop(loop.body, has_label=label is not None)
        if label:
            self.written_labels[label] = self.state.preset
        lines = self._lines(loop.body, start)
        self.state.end_loop(loop.body, has_label=label is not None, is_written_out=True)
        if len(lines) > 1:
            self.state.end_line()
        if loop.is_double:
            return put_in_brackets(lines, "[[", "]]" + times)
        return put_in_brackets(lines, f"({label})[" if label else "[", "]" + times)

    def _preset_before(self, loop: Loop, label: str) -> str:
        """What has to be written before the number of a phrase, if it needs another preset than the one that is set."""
        needed = self.written_labels[label]
        if needed in (None, self.state.preset):
            return ""
        return self.notes.set_preset(events_in(loop.body)[0]) + " "


def _silence(parts: Parts) -> int:
    """How many ticks it's silent before anything else comes."""
    return sum(part.ticks for part in takewhile(lambda part: isinstance(part, Step) and not part.event, parts))
