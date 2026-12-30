"""Lay out the text of a channel or a loop in lines that follow the music.

A line is a bar, and there's an empty line after every four bars. Whole bars that are played again share a line.
A [[ ]] over several lines has its brackets on their own lines. All other brackets are right next to the notes.
"""

from __future__ import annotations

from dataclasses import dataclass

from gen2smw.loops.steps import PHRASE_BARS, Loop, Step
from gen2smw.song_file.song_facts import SongFacts

WIDTH = 130  # characters; a longer bar is split at its middle


@dataclass(frozen=True)
class _Word:
    """Some text that stays on one line, such as a note with its bends."""

    start: int  # tick
    text: str
    rest: int = 0  # how many ticks it rests, if it's a rest


class Lines:
    """The lines so far. All times are in ticks from the start of the channel."""

    def __init__(self, song: SongFacts, start: int, end: int) -> None:
        self.bar = song.bar
        self.quarter_bar = song.quarter_bar
        self.four_bars = PHRASE_BARS * song.bar
        self.has_empty_lines = end - start > self.four_bars
        self.finished: list[str] = []
        self.words: list[_Word] = []  # of the current line
        self.line_start = start
        self.stay_until = start  # everything before this stays on the current line
        self.after_numbered_bars = False  # whether the last part was whole bars that are played by their number

    def start_part(self, part: Step | Loop, start: int, is_numbered_bars: bool) -> bool:
        """Go to a new line if a bar is over, and leave one empty if four bars are. Returns whether it did."""
        numbers_go_on = self.after_numbered_bars and is_numbered_bars
        self.after_numbered_bars = is_numbered_bars
        is_same_bar = start // self.bar == self.line_start // self.bar
        is_same_four = start // self.four_bars == self.line_start // self.four_bars
        if is_same_bar or start < self.stay_until or (numbers_go_on and is_same_four) or self._silence_goes_on(part):
            return False
        self.end_line(start)
        # A loop or a note can go past the end of the four.
        starts_four = not is_same_four and start % self.four_bars < self.quarter_bar
        if starts_four and self.has_empty_lines and not numbers_go_on:
            self.finished.append("")
        return True

    def add_note(self, text: str, start: int, end: int, silence_after: int) -> None:
        """Add a note. The silence after it stays on its line if that is shorter."""
        self.words.append(_Word(start, text))
        if silence_after < end - start and start // self.bar == end // self.bar:
            self.stay_until = max(self.stay_until, end + silence_after)

    def add_rest(self, text: str, start: int, ticks: int) -> None:
        self.words.append(_Word(start, text, ticks))

    def take_back_rest(self) -> int:
        """Remove the last word if it's a rest, so that a longer one can take its place. Returns its ticks."""
        return self.words.pop().rest if self.words and self.words[-1].rest else 0

    def add_loop(self, text: list[str], start: int, end: int, is_double: bool) -> None:
        if len(text) == 1:
            self.words.append(_Word(start, text[0]))
        else:
            self._add_lines(text, start)
        if end % self.bar >= self.quarter_bar and not is_double:
            self._finish_bar(end)

    def end_line(self, tick: int) -> None:
        if self.words:
            self.finished += _split(self.words, self.words[0].start, tick)
        self.words = []
        self.line_start = tick

    def _add_lines(self, lines: list[str], start: int) -> None:
        first, *others = lines
        if start % self.bar and first != "[[":  # it finishes the bar on this line
            first = " ".join([*(word.text for word in self.words), first])
            self.words = []
        self.end_line(start)
        self.finished += [first, *others]

    def _finish_bar(self, loop_end: int) -> None:
        """Keep the rest of the bar that a loop ended in on the same line."""
        if not self.words:
            self.words.append(_Word(loop_end - self.bar, self.finished.pop()))
        self.line_start = loop_end
        self.stay_until = loop_end + -loop_end % self.bar

    def _silence_goes_on(self, part: Step | Loop) -> bool:
        """Whether this is another whole bar of rest after whole bars of rest."""
        is_bar_of_rest = isinstance(part, Step) and not part.event and part.ticks == self.bar
        rested = self.words[-1].rest if self.words else 0
        return is_bar_of_rest and rested > 0 and rested % self.bar == 0


def put_in_brackets(lines: list[str], opening: str, closing: str) -> list[str]:
    """Next to the text, or on their own lines for a [[ ]] over several lines and for what is right around one."""
    has_several = len(lines) > 1
    is_double = opening == "[["
    if has_several and (is_double or lines[0] == "[["):
        lines = [opening, *lines]
    else:
        space = " " if lines[0].startswith(("[", "(")) else ""
        lines = [opening + space + lines[0], *lines[1:]]
    if has_several and (is_double or lines[-1].startswith("]]")):
        lines = [*lines, closing]
    else:
        space = " " if lines[-1].endswith("]") else ""
        lines = [*lines[:-1], lines[-1] + space + closing]
    return lines


def _split(words: list[_Word], start: int, end: int) -> list[str]:
    """The words of a bar as one line, or more if it's too long."""
    line = " ".join(word.text for word in words)
    middle = (start + end) // 2
    first = [word for word in words if word.start < middle]
    second = [word for word in words if word.start >= middle]
    if len(line) <= WIDTH or not first or not second:
        return [line]
    return _split(first, start, middle) + _split(second, middle, end)
