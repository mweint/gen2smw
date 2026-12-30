"""Let notes share an instrument if theirs only differ in volume. AddmusicK's v tells them apart."""

from __future__ import annotations

from dataclasses import replace

from gen2smw.instruments.instrument import Instrument
from gen2smw.score.notation import Score


def share_instruments(score: Score, instruments: list[Instrument]) -> tuple[Score, list[Instrument], list[int]]:
    """The same song with fewer instruments, those, and which of them each of the old ones has become.

    The loudest of those that only differ in volume stands for all of them.
    """
    groups: dict[Instrument, list[Instrument]] = {}
    for instrument in instruments:
        groups.setdefault(instrument.without_volume, []).append(instrument)
    kinds = [*groups]
    numbers = [kinds.index(instrument.without_volume) for instrument in instruments]
    shared = [max(group, key=lambda instrument: instrument.loudest) for group in groups.values()]
    volumes = [shared[number].written_volume(instrument.volume) if len(groups[kinds[number]]) > 1 else None
               for instrument, number in zip(instruments, numbers)]
    channels = {channel: [replace(event, instrument=numbers[event.instrument], volume=volumes[event.instrument])
                          for event in events] for channel, events in score.channels.items()}
    return replace(score, channels=channels), shared, numbers
