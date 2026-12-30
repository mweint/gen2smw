"""Let notes share an instrument if theirs only differ in volume. AddmusicK's v tells them apart."""

from __future__ import annotations

from dataclasses import replace

from gen2smw.instruments.instrument import Instrument
from gen2smw.score.notation import Event, Score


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
    change = {numbers[event.instrument] for events in score.channels.values() for event in events
              if event.volume is not None}
    volumes = [instrument.volume if len(groups[kinds[number]]) > 1 or number in change else None
               for instrument, number in zip(instruments, numbers)]
    channels = {channel: [_with_written_volumes(event, numbers[event.instrument], shared, volumes[event.instrument])
                          for event in events] for channel, events in score.channels.items()}
    return replace(score, channels=channels), shared, numbers


def _with_written_volumes(event: Event, number: int, shared: list[Instrument], volume: int | None) -> Event:
    """A note of one of the shared instruments, with AddmusicK's v. `volume` is the note's, if it doesn't change it."""
    written, volume = shared[number].written_volume, volume if event.volume is None else event.volume
    return replace(event, instrument=number, volume=None if volume is None else written(volume),
                   swells=tuple(replace(swell, volume=written(swell.volume)) for swell in event.swells))
