"""Choose the plain lengths and shared gates that preserve each held note and ring."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil

from .beat import Beat, QUARTER
from .channels import Play
from .instruments.record import Bank

# Fraction of a note sounded by AddmusicK's q0 to q7, in 256ths.
GATES = 0x33, 0x66, 0x80, 0x99, 0xB3, 0xCC, 0xE6, 0xFF
SPLIT_FROM, LONGEST = 128, 96  # driver splits longer notes into ties
WHOLE = QUARTER * 4
PLAIN = {WHOLE // n: str(n) for n in (1, 2, 4, 8, 16, 32, 64)}
for ticks, word in list(PLAIN.items()):
    for dots in (1, 2, 3):
        if ticks % (1 << dots) == 0:
            PLAIN[2 * ticks - (ticks >> dots)] = word + '.' * dots
TRIPLETS = {WHOLE // n: str(n) for n in (3, 6, 12, 24, 48)}
# Seconds: the shortest length that was tested, by how much it has to differ for a listener to notice, and how that grows
# with the length (Bergeson, Schneider & Hamstra 2001, Canadian Acoustics).
SHORTEST, NOTICED, GROWTH = .020, .012, .74


def sounding(ticks, gate):
    """Only the last tie is gated."""
    last = ticks if ticks < SPLIT_FROM else (ticks - 1) % LONGEST + 1
    return ticks - last + max(last * GATES[gate] >> 8, 1)


@dataclass(frozen=True)
class Written(Play):
    ticks: int
    gate: int = 7

    @property
    def end(self):
        return self.start + self.ticks

    @property
    def sounds(self):
        return sounding(self.ticks, self.gate)


def _options(play, limit, beat, duration):
    """Prefer a full space on the grid. Longer gaps contain real rests.

    A note may be off by a video frame, as it is in the game, but not by more than a listener notices in a short one.
    """
    start = play.start
    wanted = min(limit, beat.duration(start, duration))
    close = beat.duration(start, min(beat.frame, NOTICED * (max(duration, SHORTEST) / SHORTEST) ** GROWTH))
    bar_end = beat.bar - start % beat.bar
    room = min(limit, bar_end + beat.bar * max(0, ceil((wanted - close - bar_end) / beat.bar)))
    whole = int(max(0, wanted - close - 1) // WHOLE) * WHOLE
    plain = {whole + length for length in (*PLAIN, *TRIPLETS) if length <= WHOLE and whole + length <= room}
    options = [(ticks, gate) for ticks in plain for gate in range(len(GATES))
               if abs(sounding(ticks, gate) - wanted) <= close]
    if not options:
        return [(max(1, min(limit, round(wanted) + 1)), 7)]
    def rank(ticks):
        word = PLAIN.get(ticks - whole)
        return (ticks == room, word is not None, -word.count('.') if word else 0,
                room - ticks in PLAIN or (room - ticks) % QUARTER == 0)
    best = max(rank(ticks) for ticks, _ in options)
    return [(ticks, gate) for ticks, gate in options if rank(ticks) == best]


def lengths(channels: list[list[Play]], beat: Beat, bank: Bank) -> list[list[Written]]:
    votes = defaultdict(Counter)
    options = {}
    for line in channels:
        end = beat.loop.stop if beat.loop else float('inf')
        for play, after in zip(line, [*(n.start for n in line[1:]), end]):
            sounds = bank.lasts[play.part]
            if bank.instruments[play.instrument].release:
                sounds = min(sounds, play.part.held)
            choices = _options(play, after - play.start, beat, sounds)
            options[play] = choices
            votes[play.instrument].update({gate for _, gate in choices})

    def write(play):
        counts = votes[play.instrument]
        ticks, gate = max(options[play], key=lambda pair: (counts[pair[1]], pair[1], pair[0]))
        return Written(play.part, play.start, play.instrument, ticks, gate)
    return [[write(play) for play in line] for line in channels]
