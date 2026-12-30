"""Write down what the composer wrote: put the notes on the beat, and give them bends and lengths."""

from __future__ import annotations

from gen2smw.instruments.instrument import Instrument, Played
from gen2smw.reading import vgm
from gen2smw.reading.song import Song
from gen2smw.score.beat import bar_length, count_sixteenths, place_sounds
from gen2smw.score.bends import mark_lowered, pitch_and_bend, write_bends
from gen2smw.score.lengths import Length, choose_lengths
from gen2smw.score.notation import SETTLE, SIXTEENTH, SLOWEST_TICK, Event, Score
from gen2smw.score.placed_note import PlacedNote

FIRST_LATE = 0.010  # seconds; about how late AddmusicK starts the first notes, because it sets up all channels then


def write_score(song: Song, played: Played, instruments: list[Instrument]) -> Score:
    """Turn the song into notes that AddmusicK can play. `played` is what each SNES channel plays, from `arrange`."""
    sixteenths = count_sixteenths(played, song.seconds)
    end = sixteenths * SIXTEENTH
    tick = song.seconds / sixteenths / SIXTEENTH
    notes = _placed_notes(played, instruments, song.tuning, tick, end)
    bar = bar_length(sixteenths, notes)
    notes = write_bends(notes, bar, [instrument.wait(tick) for instrument in instruments])
    channels: dict[int, list[Event]] = {channel: [] for channel in played}
    for note, length in zip(notes, choose_lengths(notes, bar, tick)):
        channels[note.channel].append(_event(note, length))
    channels = {channel: mark_lowered(events) for channel, events in channels.items()}
    return Score(bar, end // bar, round(SLOWEST_TICK / tick - 1), channels)


def _placed_notes(played: Played, instruments: list[Instrument], tuning: float, tick: float,
                  end: int) -> list[PlacedNote]:
    """All notes on the beat, channel by channel."""
    notes = []
    for channel, starts in place_sounds(played, tick).items():
        sounds = played[channel]
        if starts[-1] == end:  # belongs to the next loop's first beat
            starts, sounds = [0, *starts[:-1]], [sounds[-1], *sounds[:-1]]
            if len(starts) > 1 and starts[1] == 0:
                raise ValueError(f"channel {channel + 1} has two notes on the first beat")
        for start, until, (sound, number) in zip(starts, [*starts[1:], end], sounds):
            instrument, room = instruments[number], until - start
            pitch, bend = pitch_and_bend(sound, instrument, tuning, tick, room)
            wanted = (sound.end - sound.start) / vgm.RATE + instrument.ring + FIRST_LATE * (start == 0)
            lasts = instrument.lasts(pitch)
            notes.append(PlacedNote(channel, start, number, pitch, bend, room, wanted / tick, lasts / tick))
    return notes


def _event(note: PlacedNote, length: Length) -> Event:
    """Give a note its length, without the slides that would be too close to its end."""
    slides = tuple(slide for slide in note.slides if slide.at <= length.ticks - SETTLE)
    return Event(note.start, length.ticks, length.gate, note.instrument, note.pitch, slides)
