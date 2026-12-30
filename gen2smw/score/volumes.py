"""Let notes share an instrument if theirs only differ in volume or vibrato. AddmusicK has commands to tell them apart."""

from __future__ import annotations

from dataclasses import replace

from gen2smw.instruments.instrument import Instrument
from gen2smw.score.notation import Event, Score, VibratoChange, tick_seconds


def share_instruments(score: Score, instruments: list[Instrument]) -> tuple[Score, list[Instrument], list[int]]:
    """The same song with fewer instruments, those, and which of them each of the old ones has become.

    The loudest of those that only differ in volume stands for all of them.
    """
    groups: dict[Instrument, list[Instrument]] = {}
    for instrument in instruments:
        groups.setdefault(_shared_part(instrument), []).append(instrument)
    kinds = [*groups]
    numbers = [kinds.index(_shared_part(instrument)) for instrument in instruments]
    shared = [replace(max(group, key=lambda instrument: instrument.loudest), vibrato=kind.vibrato)
              for kind, group in groups.items()]
    loudness = [{instrument.volume for instrument in group} for group in groups.values()]
    change = {numbers[event.instrument] for events in score.channels.values() for event in events
              if event.volume is not None}
    volumes = [instrument.volume if len(loudness[number]) > 1 or number in change else None
               for instrument, number in zip(instruments, numbers)]

    def shares(event: Event) -> Event:
        before, number = instruments[event.instrument], numbers[event.instrument]
        with_vibrato = replace(event, vibrato=_vibrato(event, before, tick_seconds(score.tempo_at(event.start))))
        return _with_written_volumes(with_vibrato, number, shared, volumes[event.instrument])

    channels = {channel: [*map(shares, events)] for channel, events in score.channels.items()}
    return replace(score, channels=channels), shared, numbers


def _shared_part(instrument: Instrument) -> Instrument:
    """What an instrument has in common with those that only differ in volume or vibrato.

    If all its notes are written the same, they need the middle of its vibrato.
    """
    needs_center = instrument.has_one_pitch and instrument.vibrato and instrument.vibrato.center
    return replace(instrument.without_volume, vibrato=instrument.vibrato if needs_center else None)


def _vibrato(event: Event, instrument: Instrument, tick: float) -> VibratoChange | None:
    """The first vibrato of a note, also if it's its instrument's. AddmusicK can't play that in a note that slides far."""
    vibrato = instrument.vibrato
    if event.vibrato or not vibrato or event.slides_far and not event.vibrato_changes:
        return event.vibrato
    return VibratoChange(instrument.wait(tick), vibrato.hz, vibrato.cents)


def _with_written_volumes(event: Event, number: int, shared: list[Instrument], volume: int | None) -> Event:
    """A note of one of the shared instruments, with AddmusicK's v. `volume` is the note's, if it doesn't change it."""
    written, volume = shared[number].written_volume, volume if event.volume is None else event.volume
    return replace(event, instrument=number, volume=None if volume is None else written(volume),
                   swells=tuple(replace(swell, volume=written(swell.volume)) for swell in event.swells))
