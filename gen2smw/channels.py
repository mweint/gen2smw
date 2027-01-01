"""Keep each Genesis voice on its own channel, including the DAC on voice six."""

from dataclasses import dataclass

from .beat import Beat
from .instruments.record import Bank
from .reading.song import Part

CHANNELS = 8  # S-DSP voices


@dataclass(frozen=True)
class Play:
    part: Part
    start: int
    instrument: int


def assign(beat: Beat, bank: Bank) -> list[list[Play]]:
    voices = {}
    for part, start in beat.starts.items():
        voices.setdefault(part.source.voice, []).append(Play(part, start, bank.numbers[part]))
    if len(voices) > CHANNELS:
        raise ValueError("More than eight voices")
    return [voices[k] for k in sorted(voices)]
