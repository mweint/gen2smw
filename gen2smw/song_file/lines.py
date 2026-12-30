"""Lay out the text of a channel or a loop in lines that follow the music.

A line is a bar, and there's an empty line after every paragraph, which is four bars or a phrase. Whole bars that are played again share a line.
A [[ ]] over several lines has its brackets on their own lines. All other brackets are right next to the notes.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

from gen2smw.loops.steps import Loop, Step
from gen2smw.score.notation import PHRASE_BARS
from gen2smw.song_file.song_facts import SongFacts

WIDTH = 130  # characters; a longer bar is split


@dataclass(frozen=True)
class _Word:
    """Some text that stays on one line, such as a note with its bends."""

    start: int  # tick
    text: str
    rest: int = 0  # how many ticks it rests, if it's a rest


class Lines:
    """The lines so far. All times are in ticks from the start of the channel, or from its /.

    `paragraphs` has the times where one starts.
    """

    def __init__(self, song: SongFacts, paragraphs: list[int], start: int, end: int) -> None:
        self.bar = song.bar
        self.beat = song.beat
        self.paragraphs = paragraphs
        self.has_empty_lines = end - start > PHRASE_BARS * song.bar
        self.finished: list[str] = []
        self.words: list[_Word] = []  # of the current line
        self.line_start = start
        self.stay_until = start  # everything before this stays on the current line
        self.after_numbered_bars = False  # whether the last part was whole bars that are played by their number

    def start_part(self, part: Step | Loop, start: int, is_numbered_bars: bool) -> bool:
        """Go to a new line if a bar is over, and leave one empty if a paragraph is. Returns whether it did."""
        numbers_go_on = self.after_numbered_bars and is_numbered_bars
        self.after_numbered_bars = is_numbered_bars
        is_same_bar = start // self.bar == self.line_start // self.bar
        paragraph = self._paragraph_at(start)
        is_same = paragraph == self._paragraph_at(self.line_start)
        if is_same_bar or start < self.stay_until or (numbers_go_on and is_same) or self._silence_goes_on(part):
            return False
        self.end_line(start)
        # A loop or a note can go past the end of a paragraph.
        starts_another = not is_same and start - paragraph < self.beat
        if starts_another and self.has_empty_lines and not numbers_go_on:
            self.finished.append("")
        return True

    def _paragraph_at(self, time: int) -> int:
        """When the paragraph starts that a time is in."""
        return self.paragraphs[bisect.bisect(self.paragraphs, time) - 1]

    def add_note(self, text: str, start: int, end: int, silence_after: int) -> None:
        """Add a note. The silence after it stays on its line if that is shorter.

        So does the silence in the rest of a bar that a note is held into.
        """
        self.words.append(_Word(start, text))
        if end % self.bar == 0:
            return
        bar_line = (end // self.bar + 1) * self.bar
        is_held_into_bar = start // self.bar < end // self.bar
        if end + silence_after >= bar_line if is_held_into_bar else silence_after < end - start:
            self.stay_until = max(self.stay_until, min(end + silence_after, bar_line))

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
        if end % self.bar >= self.beat and not is_double:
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
    """Next to the text, or on their own lines for a [[ ]] over several lines and for what is right around one.

    A bracket has a space if there's another loop right inside it, and so does the other one on its line.
    """
    has_several = len(lines) > 1
    is_double = opening == "[["
    starts_with_loop, ends_with_loop = lines[0].startswith(("[", "(")), lines[-1].endswith(("]", ")"))
    if not has_several:
        starts_with_loop = ends_with_loop = starts_with_loop or ends_with_loop
    if has_several and (is_double or lines[0] == "[["):
        lines = [opening, *lines]
    else:
        lines = [opening + " " * starts_with_loop + lines[0], *lines[1:]]
    if has_several and (is_double or lines[-1].startswith("]]")):
        lines = [*lines, closing]
    else:
        lines = [*lines[:-1], lines[-1] + " " * ends_with_loop + closing]
    return lines


def _split(words: list[_Word], start: int, end: int) -> list[str]:
    """The words of a bar as one line, or as few as it takes, with breaks at the strongest beats.

    A note with very many bends can take several lines.
    """
    best: list[tuple[int, int, list[str]]] = [(0, 0, [])]  # lines, how weak their beats are, and their text
    for count in range(1, len(words) + 1):
        options = []
        for first in reversed(range(count)):
            if first and words[first].start == words[first - 1].start:
                continue  # a new tempo or instrument stays with its note
            line = " ".join(word.text for word in words[first:count])
            if len(line) > WIDTH and any(word.start > words[first].start and not word.rest for word in words[first:count]):
                break
            lines, weakness, text = best[first]
            weakness += _weakness(words[first - 1].start, words[first].start, start, end) if first else 0
            options.append((lines + 1, weakness, [*text, line]))
        best.append(min(options))
    return [part for line in best[-1][2] for part in _split_note(line)]


def _split_note(line: str) -> list[str]:
    """A line that is too long because of one note, in two or more. Each starts with a tie of that note."""
    parts = []
    while len(line) > WIDTH and (tie := line.rfind(" ^", 0, WIDTH)) > 0:
        parts.append(line[:tie])
        line = line[tie + 1:]
    return [*parts, line]


def _weakness(before: int, after: int, start: int, end: int) -> int:
    """1 if the middle of the bar is between two words, 2 if the middle of a half is, and so on."""
    parts = 2
    while (before - start) * parts // (end - start) == (after - start) * parts // (end - start):
        parts *= 2
    return parts.bit_length() - 1
