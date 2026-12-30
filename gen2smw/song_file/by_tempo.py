"""Give an instrument one name for each tempo it plays in, if AddmusicK counts ticks for something in it.

A vibrato, a tremolo and a slide of the volume take a number of ticks. After a t, those are longer or shorter, so they
need other numbers. A name that sets those for the new tempo is all that a channel has to say then.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

from gen2smw.instruments.instrument import Instrument
from gen2smw.score.notation import Event, Score, tick_seconds
from gen2smw.song_file.codes import instrument_codes
from gen2smw.song_file.song_facts import tremolo_command, vibrato_command


def split_by_tempo(score: Score, instruments: list[Instrument],
                   names: list[str]) -> tuple[Score, list[Instrument], list[str]]:
    """The song with an instrument for each tempo, those, and their names.

    The tempo that most of its notes are in keeps the plain name. The others go after all instruments, as nameT60.
    """
    if not score.tempo_changes:
        return score, instruments, names
    events = [event for same_channel in score.channels.values() for event in same_channel]
    notes_in: list[Counter[int]] = [Counter() for _ in instruments]  # by tempo
    for event in events:
        notes_in[event.instrument][score.tempo_at(event.start)] += 1
    with_own_vibrato = {event.instrument for event in events if event.vibrato or event.vibrato_changes}

    numbers: dict[tuple[int, int], int] = {}  # by the old number and the tempo
    kinds = [(number, notes.most_common(1)[0][0] if notes else score.tempo) for number, notes in enumerate(notes_in)]
    for number, instrument in enumerate(instruments):
        known: dict[tuple, int] = {}
        for tempo, _ in notes_in[number].most_common():
            commands = tempo if number in with_own_vibrato else _commands(instrument, tempo)
            if known and commands not in known:
                known[commands] = len(kinds)
                kinds.append((number, tempo))
            numbers[number, tempo] = known.setdefault(commands, number)

    def renumbered(event: Event) -> Event:
        return replace(event, instrument=numbers[event.instrument, score.tempo_at(event.start)])

    channels = {channel: [*map(renumbered, same_channel)] for channel, same_channel in score.channels.items()}
    return (replace(score, channels=channels, instrument_tempos=tuple(tempo for _, tempo in kinds)),
            [instruments[number] for number, _ in kinds],
            [*names, *(f"{names[number]}T{tempo}" for number, tempo in kinds[len(instruments):])])


def _commands(instrument: Instrument, tempo: int) -> tuple:
    """Everything in an instrument that depends on the tempo."""
    tick = tick_seconds(tempo)
    vibrato = instrument.vibrato and vibrato_command(instrument.vibrato, instrument.wait(tick), tick)
    return vibrato, tremolo_command(instrument, tick), *instrument_codes(instrument, tick)
