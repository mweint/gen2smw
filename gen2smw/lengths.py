"""Choose the plain lengths and shared gates that preserve each held note and ring."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil, floor

import numpy as np

from .bars import alike, places
from .beat import Beat, QUARTER
from .channels import Play
from .emulator import SNES_RATE
from .instruments.power import STEP, last_above, levels
from .instruments.record import SILENT, Bank
from .instruments.sample import SLOPES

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
LENGTHS = PLAIN | TRIPLETS
# Seconds: the shortest length that was tested, by how much it has to differ for a listener to notice, and how that grows
# with the length (Bergeson, Schneider & Hamstra 2001, Canadian Acoustics).
SHORTEST, NOTICED, GROWTH = .020, .012, .74
# Seconds: the driver lets go of a note at the start of a tick, but starts one only after it has read the next commands. That's the
# median of 2,150 notes in 4 songs, measured at the chip on 2027-01-02, and nine tenths of them are within VARIES of it.
LATE, VARIES = .005, .003
OFF = .031 - VARIES  # seconds, the most that the sound check lets a length be off


def sounding(ticks, gate):
    """Only the last tie is gated."""
    last = ticks if ticks < SPLIT_FROM else (ticks - 1) % LONGEST + 1
    return ticks - last + max(last * GATES[gate] >> 8, 1)


@dataclass(frozen=True)
class Written(Play):
    ticks: int
    gate: int = 7
    rests: int = 0  # ticks of rest after it that have to be one rest, so that it can ring out
    stops: bool = False  # let go of without the instrument's release

    @property
    def end(self):
        return self.start + self.ticks

    @property
    def sounds(self):
        return sounding(self.ticks, self.gate)


def _rests(start, form, ring, limit, room, bar):
    """Ticks of the one rest that lets this note ring for so long, or None if none does.

    The driver gates a rest as it gates a note, and then stops what still rings. So that rest goes on to the first bar line, or
    else up to the next note, where its gate comes late enough.
    """
    ticks, gate = form
    left = min(ring, limit - 1) - ticks
    if left <= 0:
        return 0
    last = min(room - ticks, left + LONGEST + bar)  # always long enough if it isn't up to the next note
    lines = range(bar - (start + ticks) % bar, last, bar)
    return next((rest for rest in (*lines, last) if rest > 0 and sounding(rest, gate) >= left), None)


def _runs_out(item, silent):
    """When the envelope of a note that's silent in the game before it's let go of has run out, or None if the release is faster."""
    def level(seconds):
        return 20 * np.log10(item.sample.envelope(seconds) + 1e-9)
    times = np.arange(silent, silent + (SILENT + level(silent)) / -SLOPES[item.release], STEP)
    return next(iter(times[level(times) < -SILENT]), None)


def _forms(limit, wanted, least, most, bar_end, bar, rings):
    """Every plain length and gate that lets go of the note in time. Exact ticks only if there is none."""
    room = min(limit, bar_end + bar * max(0, ceil((least - bar_end) / bar)))
    whole = int(max(0, least - 1) // WHOLE) * WHOLE
    plain = {whole + length for length in (*PLAIN, *TRIPLETS) if length <= WHOLE and whole + length <= room}
    return [(ticks, gate) for ticks in plain for gate in range(len(GATES))
            if least <= sounding(ticks, gate) <= most and rings((ticks, gate)) is not None] or [(max(1, min(limit, round(wanted) + 1)), 7)]


def lengths(channels: list[list[Play]], beat: Beat, bank: Bank) -> list[list[Written]]:
    """A note is let go of when the game does, as far as a listener notices. An instrument has one usual gate."""
    heard, forms, rests, usual, dead = {}, {}, {}, defaultdict(Counter), set()
    seam = beat.loop.start if beat.loop else 0
    for line in channels:
        end = beat.loop.stop if beat.loop else float('inf')
        for play, after in zip(line, [*(n.start for n in line[1:]), end]):
            sounds, item = bank.lasts[play.part], bank.instruments[play.instrument]
            out = None
            if item.release:
                out = _runs_out(item, sounds) if sounds < play.part.held else None
                sounds = out or min(sounds, play.part.held)
            limit = after - play.start
            wanted = min(limit, beat.duration(play.start, sounds + LATE))
            off = min(OFF, NOTICED * (max(sounds, SHORTEST) / SHORTEST) ** GROWTH)
            close = beat.duration(play.start, off)
            # Once a sample without a loop has run out, it doesn't matter when it's let go of.
            runs = len(item.sample.wave) / item.sample.rate * item.tuning.hz / min(hz for _, hz in play.part.pitches)
            over = item.sample.loop is None and runs <= sounds + off
            heard[play] = limit, wanted, wanted if out else wanted - close, limit if over or out else wanted + close
            rung = (last_above(levels(play.part.audio), SILENT) + 1) * STEP
            ring = item.release and floor(beat.duration(play.start, rung - off))
            # The game can also silence a note that would ring. At the log's end there's no telling.
            if item.release and play.part.held <= sounds and rung <= sounds + off < len(play.part.audio) / SNES_RATE:
                dead.add(play)

            def rings(form, start=play.start, ring=ring, limit=limit):
                # What the song comes back to starts with a rest of its own.
                room = min(limit, seam - start) if start + form[0] <= seam else limit
                return _rests(start, form, ring, limit, room, beat.bar)
            rests[play] = rings
            forms[play] = _forms(*heard[play], beat.bar - play.start % beat.bar, beat.bar, rings)
            full = [form for form in forms[play] if form[0] == limit]  # up to the next note, without a rest
            # How close each gate comes counts too, or else a whole instrument ends up at the edge of what fits.
            late = [(gate, sounding(ticks, gate) - wanted) for ticks, gate in full or forms[play]]
            usual[play.instrument].update(dict(sorted(
                (gate, max(0.001, 1 - (max(0, -by) if over or out else abs(by)) / close)) for gate, by in late)))

    def fits(play, form):
        limit, _, least, most = heard[play]
        return form in forms[play] or form[0] <= limit and least <= sounding(*form) <= most and rests[play](form) is not None

    chosen = {}
    for times in places(channels, beat, bank):
        room, counts = min(heard[play][0] for play in times), usual[times[0].instrument]

        def plain(form):
            ticks, gate = form
            word = LENGTHS.get(ticks % WHOLE or WHOLE, '')
            return counts[gate], gate, ticks == room, bool(word), -word.count('.'), -sum(
                abs(sounding(*form) - heard[play][1]) for play in times)
        chosen |= alike(times, dict.fromkeys(form for play in times for form in forms[play]), fits, plain)
    return [[Written(play.part, play.start, play.instrument, *chosen[play], rests[play](chosen[play]) or 0,
                     play in dead and chosen[play][0] < heard[play][0]) for play in line] for line in channels]
