"""Write what the words in the channels stand for: the instruments' names, and the commands for bends and long notes."""

from __future__ import annotations

import math
from collections import Counter

from gen2smw.loops.steps import events_in, steps_in
from gen2smw.reading.ym2612 import Speakers
from gen2smw.score.notation import Event
from gen2smw.song_file.codes import number_codes, run_codes
from gen2smw.song_file.notes import BEND, LEGATO, SLIDE_NOWHERE, UNBEND
from gen2smw.song_file.song_facts import TREMOLO_OFF, VIBRATO_STILL, Manner, SongFacts

FIRST_INSTRUMENT = 30  # AddmusicK's number for the first of a song's own instruments
PANS = {Speakers.RIGHT: 0, Speakers.BOTH: 10, Speakers.LEFT: 20}  # AddmusicK's y
COMMANDS = {BEND: "$FA$02$FF $EE$FF", UNBEND: "$FA$02$00 $EE$00", LEGATO: "$F4$01"}
EXPLANATIONS = {
    VIBRATO_STILL: "no vibrato, but it lets $EE bend a note that is playing",
    BEND: "a semitone down and up again, so that $EE can bend a note down",
    UNBEND: "back to normal after that",
    LEGATO: "on and off again, so that the last note is held when the song loops",
    SLIDE_NOWHERE: "a slide to the same note, so that $EE can bend it before the vibrato starts",
}
SLIDE_WITHOUT_VIBRATO = "a slide to the same note, so that $EE can bend it while there's no vibrato"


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
    macros |= {word: COMMANDS[word] for word in odd_commands if word in COMMANDS}
    width = max(map(len, macros))
    explanations = dict(EXPLANATIONS)
    if not any(slide.early for event in song.events for slide in event.slides):
        explanations[SLIDE_NOWHERE] = SLIDE_WITHOUT_VIBRATO
    return [*(f"; {command}: {explanations[command]}" for command in odd_commands),
            *(f'"{word:<{width}} = {commands}"' for word, commands in macros.items())]


def _odd_commands(song: SongFacts) -> list[str]:
    """The ones with an explanation that this song uses."""
    is_used = {
        VIBRATO_STILL: VIBRATO_STILL in song.vibratos,
        BEND: any(event.lowered for event in song.events),
        # A channel where all notes are lowered never goes back.
        UNBEND: any(len({event.lowered for event in events_in(parts)}) > 1 for parts in song.channels),
        LEGATO: any(step.hold and step.hold.has_legato for parts in song.channels for step in steps_in(parts)),
        SLIDE_NOWHERE: any(slide.early or slide.ticks == 1 and math.floor(slide.pitch) == math.floor(before)
                           for event in song.events for before, slide in zip(event.pitches, event.slides)),
    }
    return [command for command in EXPLANATIONS if is_used[command]]


def _instrument(song: SongFacts, number: int, manner: Manner) -> str:
    """Its number, volume, pan, octave, q, tuning, vibrato, tremolo and codes."""
    instrument, neighbors = song.instruments[number], song.in_same_channels(number)
    words = [f"@{FIRST_INSTRUMENT + song.line_numbers[number]}", f"v{instrument.volume}"]
    if any(song.instruments[neighbor].speakers != Speakers.BOTH for neighbor in neighbors):
        words.append(f"y{PANS[instrument.speakers]}")
    if number not in song.set_by_channel:
        words.append(str(manner))
    if number in song.set_fraction:
        words.append(f"$EE${song.fractions[number]:02X}")
    if neighbors & song.have_vibrato:
        words.append(song.vibratos[number])
    if any(song.tremolos[neighbor] != TREMOLO_OFF for neighbor in neighbors):
        words.append(song.tremolos[number])
    if not instrument.slides and any(song.instruments[neighbor].slides for neighbor in neighbors):
        words.append(f"$E8$01${instrument.volume:02X}")  # stops the other one's slide, which v doesn't
    if any(song.codes[neighbor] for neighbor in neighbors):
        words += run_codes(song.codes[number], number_codes(song.codes))
    return " ".join(words)
