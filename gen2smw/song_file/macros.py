"""Write what the words in the channels stand for: the instruments' names, and the tuning for bends."""

from __future__ import annotations

from collections import Counter

from gen2smw.loops.steps import events_in
from gen2smw.score.notation import Event
from gen2smw.song_file.notes import BEND, SLIDE_NOWHERE, UNBEND
from gen2smw.song_file.song_facts import VIBRATO_OFF, VIBRATO_STILL, Manner, SongFacts

FIRST_INSTRUMENT = 30  # AddmusicK's number for the first of a song's own instruments
TUNINGS = {BEND: "$FA$02$FF $EE$FF", UNBEND: "$FA$02$00 $EE$00"}
EXPLANATIONS = {
    VIBRATO_STILL: "no vibrato, but it lets $EE bend a note that is playing",
    BEND: "a semitone down and up again, so that $EE can bend a note down",
    UNBEND: "back to normal after that",
    SLIDE_NOWHERE: "a slide to the same note, so that $EE can bend it before the vibrato starts",
}


def common_manners(song: SongFacts, named: list[Event]) -> list[Manner]:
    """The octave and q of most notes that come right after each instrument's name, which are `named`."""
    manners = []
    for number in range(len(song.instruments)):
        after_name = [song.manner_of(event) for event in named if event.instrument == number]
        all_notes = [song.manner_of(event) for event in song.events if event.instrument == number]
        octave = _most_common([manner.octave for manner in after_name], [manner.octave for manner in all_notes])
        gate = _most_common([manner.gate for manner in after_name], [manner.gate for manner in all_notes])
        manners.append(Manner(octave, gate))
    return manners


def _most_common(after_name: list[int], all_notes: list[int]) -> int:
    """The value that comes most often after the name. If two come as often there, all notes count."""
    times, times_in_all = Counter(after_name), Counter(all_notes)
    return max(times, key=lambda value: (times[value], times_in_all[value]))


def write_macros(song: SongFacts, manners: list[Manner]) -> list[str]:
    """The definitions, after comments that explain the odd ones."""
    odd_commands = _odd_commands(song)
    macros = {name: _instrument(song, number, manners[number]) for number, name in enumerate(song.names)}
    macros |= {word: TUNINGS[word] for word in odd_commands if word in TUNINGS}
    width = max(map(len, macros))
    return [*(f"; {command}: {EXPLANATIONS[command]}" for command in odd_commands),
            *(f'"{word:<{width}} = {commands}"' for word, commands in macros.items())]


def _odd_commands(song: SongFacts) -> list[str]:
    """The ones with an explanation that this song uses."""
    is_used = {
        VIBRATO_STILL: VIBRATO_STILL in song.vibratos,
        BEND: any(event.lowered for event in song.events),
        # A channel where all notes are lowered never goes back.
        UNBEND: any(len({event.lowered for event in events_in(parts)}) > 1 for parts in song.channels),
        SLIDE_NOWHERE: any(slide.early for event in song.events for slide in event.slides),
    }
    return [command for command in EXPLANATIONS if is_used[command]]


def _instrument(song: SongFacts, number: int, manner: Manner) -> str:
    """Its number, volume, octave, q and vibrato."""
    words = [f"@{FIRST_INSTRUMENT + number}", f"v{song.instruments[number].sample.volume}"]
    if number not in song.set_by_channel:
        words.append(str(manner))
    if _needs_vibrato(song, number):
        words.append(song.vibratos[number])
    return " ".join(words)


def _needs_vibrato(song: SongFacts, number: int) -> bool:
    """Whether it has vibrato, or another in its channels does, which would stay on."""
    in_same_channels = set().union(*(channel for channel in song.channel_instruments if number in channel))
    return any(song.vibratos[other] != VIBRATO_OFF for other in in_same_channels)
