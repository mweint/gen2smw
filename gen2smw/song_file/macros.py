"""Write what the words in the channels stand for: the instruments' names, and the commands for bends and long notes."""

from __future__ import annotations

import math
from collections import Counter

from gen2smw.loops.steps import events_in, loops_in, steps_in
from gen2smw.reading.ym2612 import Speakers
from gen2smw.song_file.codes import STOP_SLIDE, number_codes, pan, restore_code, run_codes, stop_slide
from gen2smw.song_file.notes import BEND, LEGATO, MOVE, SLIDE_NOWHERE, UNBEND, Named
from gen2smw.song_file.song_facts import TREMOLO_OFF, VIBRATO_STILL, NamedSettings, SongFacts

FIRST_INSTRUMENT = 30  # AddmusicK's number for the first of a song's own instruments
COMMANDS = {BEND: "$FA$02$FF", UNBEND: "$FA$02$00 $EE$00", LEGATO: "$F4$01"}
AMPLIFY = "$FA$03"
EXPLANATIONS = {
    STOP_SLIDE: "sets the volume as v does, and stops a slide that the note before can leave going",
    AMPLIFY: "louder than v255, by so many 256ths",
    MOVE: "plays the phrase after it so many semitones higher, or lower from $80 up",
    VIBRATO_STILL: "no vibrato, but it lets $EE bend a note that is playing",
    BEND: "a semitone down, so that $EE can bend a note down from $FF",
    UNBEND: "back to normal",
    LEGATO: "on and off again, to hold the last note when the song loops",
    SLIDE_NOWHERE: "a slide to the same note, so that $EE can bend it before the vibrato starts",
}
SLIDE_WITHOUT_VIBRATO = "a slide to the same note, so that $EE can bend it while there's no vibrato"


def common_settings(song: SongFacts, named: list[Named]) -> list[NamedSettings]:
    """What each instrument's name sets for the notes that come right after it, which are `named`.

    It sets the octave, q or vibrato of most of them if much fewer notes have to say it then. But it only sets a q for
    several notes, and a vibrato that all of them have. AddmusicK would lose time if it set one, and then the note's own.
    """
    settings = []
    for number in range(len(song.instruments)):
        after = [one for one in named if one.event.instrument == number]
        all_notes = [event for event in song.events if event.instrument == number]
        volumes = _most_common([one.event.volume for one in after], [event.volume for event in all_notes])
        presets = [song.preset_of(one.event) for one in after]
        vibrato = _worth_setting([(one.vibrato, preset.vibrato) for one, preset in zip(after, presets)])
        settings.append(NamedSettings(
            _worth_setting([(one.octave, song.manner_of(one.event).octave) for one in after]),
            _worth_setting([(one.gate, one.event.gate) for one in after]) if len(after) > 1 else None,
            vibrato if len({preset.vibrato for preset in presets}) == 1 else None, volumes))
    return settings


def _worth_setting(notes: list[tuple[int | str | None, int | str]]) -> int | str | None:
    """What most notes need, if that saves more than half of the times that they'd have to say it.

    `notes` has what is set before each one, and what it needs.
    """
    [(usual, times)] = Counter(needed for _, needed in notes).most_common(1)
    changes = sum(before != needed for before, needed in notes)
    return usual if changes and len(notes) - times < changes / 2 else None


def _most_common(after_name: list[int | None], all_notes: list[int | None]) -> int | None:
    """The value that comes most often after the name. If two come as often there, all notes count."""
    times, times_in_all = Counter(after_name), Counter(all_notes)
    return max(times, key=lambda value: (times[value], times_in_all[value]))


def needs_words(song: SongFacts) -> bool:
    """Whether there are words for commands."""
    return any(command in COMMANDS for command in _odd_commands(song))


def definitions(song: SongFacts, settings: list[NamedSettings]) -> dict[str, str]:
    """What the words in the channels stand for."""
    macros = {name: _instrument(song, number, settings[number]) for number, name in enumerate(song.names)}
    return macros | {word: COMMANDS[word] for word in _odd_commands(song) if word in COMMANDS}


def write_macros(song: SongFacts, macros: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """The definitions, and what odd commands do that aren't in them. In here, the odd ones have a comment."""
    odd_commands = _odd_commands(song)
    width = max(map(len, macros), default=0)
    explanations = dict(EXPLANATIONS)
    if not any(slide.early for event in song.events for slide in event.slides):
        explanations[SLIDE_NOWHERE] = SLIDE_WITHOUT_VIBRATO
    comments = {command: f"; {command}: {explanations[command]}" for command in odd_commands if command not in COMMANDS}
    here = [command for command in comments if any(command in commands for commands in macros.values())]
    tempos = [*dict.fromkeys(song.tempo_endings)]
    return [*(comments.pop(command) for command in here),
            *([f"; {', '.join(tempos)}: the same instrument, for that tempo"] if tempos else []),
            *(f'"{word:<{width}} = {commands}"' + (f" ; {explanations[word]}" if word in odd_commands else "")
              for word, commands in macros.items())], comments


def _odd_commands(song: SongFacts) -> list[str]:
    """The ones with an explanation that this song uses."""
    is_used = {
        STOP_SLIDE: any(map(song.stops_slides, range(len(song.instruments)))),
        AMPLIFY: any(instrument.amplification for instrument in song.instruments),
        MOVE: any(loop.moved for parts in song.channels for loop in loops_in(parts)),
        VIBRATO_STILL: any(song.preset_of(event).vibrato == VIBRATO_STILL for event in song.events),
        BEND: any(event.lowered for event in song.events),
        # A channel where all notes are lowered never goes back.
        UNBEND: any(len({event.lowered for event in events_in(parts)}) > 1 for parts in song.channels),
        LEGATO: any(step.hold and step.hold.has_legato for parts in song.channels for step in steps_in(parts)),
        SLIDE_NOWHERE: any(slide.early or slide.ticks == 1 and math.floor(slide.pitch) == math.floor(before)
                           for event in song.events for before, slide in zip(event.pitches, event.slides)),
    }
    return [command for command in EXPLANATIONS if is_used[command]]


def _instrument(song: SongFacts, number: int, settings: NamedSettings) -> str:
    """Its number, volume, pan, octave, q, tuning, vibrato, tremolo and codes.

    What is normal is only set after an instrument that sets something else.
    """
    instrument, nearby = song.instruments[number], {number, *song.instruments_before[number]}
    volume = instrument.written_volume(instrument.volume) if settings.volume is None else settings.volume
    words = [f"@{FIRST_INSTRUMENT + song.line_numbers[number]}"]
    if not instrument.slides:  # those set it themselves when a note starts
        words.append(stop_slide(volume) if song.stops_slides(number) else f"v{volume}")
    if any(song.instruments[other].amplification for other in nearby):
        words.append(f"{AMPLIFY}${instrument.amplification:02X}")
    if number in song.pans and any(song.instruments[other].speakers != Speakers.BOTH for other in nearby):
        words.append(pan(instrument.speakers))
    if settings.octave is not None:
        words.append(f"o{settings.octave}")
    if settings.gate is not None:
        words.append(f"q{settings.gate}f")
    if number in song.set_fraction:
        words.append(f"$EE${song.fractions[number]:02X}")
    if settings.vibrato:
        words.append(settings.vibrato)
    if any(song.tremolos[other] != TREMOLO_OFF for other in nearby):
        words.append(song.tremolos[number])
    codes = [code for code in song.codes[number] if settings.restores or code != restore_code(song.codes[number])]
    words += run_codes(codes, number_codes(song.codes), [song.codes[other] for other in song.instruments_before[number]])
    return " ".join(words)
