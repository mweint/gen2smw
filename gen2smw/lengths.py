"""Hold a note through its release, up to the following attack."""

from dataclasses import dataclass

from .beat import Beat
from .channels import Play
from .instruments.record import Bank


@dataclass(frozen=True)
class Written(Play):
    ticks: int

    @property
    def end(self):
        return self.start + self.ticks


def lengths(channels: list[list[Play]], beat: Beat, bank: Bank) -> list[list[Written]]:
    return [_line(line, beat, bank) for line in channels]


def _line(line, beat, bank):
    written = []
    for i, play in enumerate(line):
        seconds = play.part.held + bank.instruments[play.instrument].ring
        # With $F4 $02 the driver releases a tick before the written end.
        ticks = max(1, beat.ticks(play.start, seconds) + 1)
        if i + 1 < len(line):
            ticks = min(ticks, line[i + 1].start - play.start)
        if beat.loop:
            ticks = min(ticks, beat.loop.stop - play.start)
        written.append(Written(play.part, play.start, play.instrument, ticks))
    return written
