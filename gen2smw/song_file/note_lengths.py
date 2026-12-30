"""Write how long a note is."""

from __future__ import annotations

from collections import Counter
from functools import cache

from gen2smw.score.notation import SIXTEENTH, THIRTY_SECOND

# All in ticks
WHOLE_NOTE = 16 * SIXTEENTH
DEFAULTS = SIXTEENTH, 2 * SIXTEENTH, 4 * SIXTEENTH  # the lengths that l can stand for
TRIPLETS = {WHOLE_NOTE // number: str(number) for number in (3, 6, 12, 24, 48)}
SHORTEST_TRIPLET = min(TRIPLETS)
TIED_TRIPLETS = [ticks for ticks in TRIPLETS if ticks < 2 * SIXTEENTH]  # longer ones are hard to read after a tie
MOST_DOTS = 3
MOST_SIGNS = 4  # lengths and dots in a note that are easy to read, without its whole notes


def has_triplet(starts: list[int]) -> bool:
    """Whether any three notes of a channel, which start at these ticks, are a triplet."""
    return any(second - first == third - second in TRIPLETS
               for first, second, third in zip(starts, starts[1:], starts[2:]))


def _plain_lengths() -> dict[int, str]:
    """Ticks to lengths, longest first. Each dot adds half of what came before it, so 4.. is 4.^16."""
    lengths = {}
    for number in (1, 2, 4, 8, 16, 32):
        ticks = WHOLE_NOTE // number
        for dots in range(MOST_DOTS + 1):
            last_added = ticks >> dots
            if last_added >= THIRTY_SECOND:
                lengths[2 * ticks - last_added] = f"{number}{'.' * dots}"
    return dict(sorted(lengths.items(), reverse=True))


PLAIN_LENGTHS = _plain_lengths()


def single_length(ticks: int, has_triplets: bool) -> str:
    """A length without ties."""
    return PLAIN_LENGTHS.get(ticks) or has_triplets and TRIPLETS.get(ticks) or f"={ticks}"


def tied_length(ticks: int, has_triplets: bool) -> str:
    """A length as notes that are tied together, or in ticks if it's off the beat or takes too many of them."""
    if has_triplets and ticks in TRIPLETS:
        return TRIPLETS[ticks]
    ways = [[PLAIN_LENGTHS[length] for length in _tied_notes(ticks - triplet)] + ([TRIPLETS[triplet]] if triplet else [])
            for triplet in (0, *(TIED_TRIPLETS if has_triplets else ()))
            if triplet <= ticks and (ticks - triplet) % THIRTY_SECOND == 0]
    if not ways:
        return f"={ticks}"
    notes = min(ways, key=_signs)
    return "^".join(notes) if _signs(notes) <= MOST_SIGNS else f"={ticks}"


def _signs(notes: list[str]) -> int:
    """How many lengths and dots there are to read, without whole notes."""
    return sum(len(note.lstrip("0123456789")) + (note.strip(".") != "1") for note in notes)


@cache
def _tied_notes(ticks: int) -> tuple[int, ...]:
    """The notes that are so long together, longest first, with the fewest ties and dots, and then the fewest ties."""
    if not ticks:
        return ()
    ways = [(length, *_tied_notes(ticks - length)) for length in PLAIN_LENGTHS if length <= ticks]
    return min(ways, key=lambda notes: (sum(len(PLAIN_LENGTHS[note].strip("0123456789")) + 1 for note in notes), len(notes)))


def best_default(lengths: list[int], has_triplets: bool) -> int:
    """The ticks that l should stand for in a channel with these lengths.

    It's the most common one. A length that often starts another, like 4 in 4^16, has to be written there anyway.
    """
    times = Counter(lengths)
    texts = [tied_length(ticks, has_triplets) for ticks in lengths]
    times_tied = Counter(text.split("^")[0] for text in texts if "^" in text)
    return max(DEFAULTS, key=lambda ticks: times[ticks] - times_tied[PLAIN_LENGTHS[ticks]])
