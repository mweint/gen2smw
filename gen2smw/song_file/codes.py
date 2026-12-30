"""Write the codes that AddmusicK runs by itself when a note starts, a while later, or when it's let go."""

from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.slides import Slide
from gen2smw.reading.ym2612 import Speakers

FIRST_CODE = 800
AT_KEY_ON, LATER, AT_KEY_OFF = -1, 1, 3  # when to run a code
NO_LATER, NO_KEY_ON, NONE = 7, 8, 0  # what turns off the codes for later or key off, the ones for key on, or both
OWN_ENVELOPE = "$F4$09"  # the command for it
STOP_SLIDE = "$E8$01"  # it slides for one tick, to a volume that comes after it
LONGEST_SLIDE = 255  # ticks
PANS = {Speakers.RIGHT: 0, Speakers.BOTH: 10, Speakers.LEFT: 20}  # AddmusicK's y


class Code(NamedTuple):
    explanation: str
    commands: str
    when: str


def instrument_codes(instrument: Instrument, tick: float) -> list[Code]:
    """What to run for an instrument."""
    codes = []
    if instrument.slides:
        start, first, *later = instrument.slides
        restore = f"{OWN_ENVELOPE} " if instrument.release else ""
        volume = _volume(instrument, start)
        if first.start:
            codes.append(Code("when a note starts: its volume, which stops the slide of the note before",
                              f"{restore}{stop_slide(volume)}", str(AT_KEY_ON)))
            later = [first, *later]
        else:
            codes.append(Code("when a note starts: its volume, and where that slides to",
                              f"{restore}v{volume} {slide_command(instrument, first, tick)}", str(AT_KEY_ON)))
        codes += [Code("later in a note: where the volume slides to then", slide_command(instrument, slide, tick),
                       f"{LATER},={round(slide.start / tick)}") for slide in later]
    elif instrument.release:
        codes.append(Code("when a note starts: back to its instrument's own envelope", OWN_ENVELOPE, str(AT_KEY_ON)))
    if instrument.release:
        attack, sustain = replace(instrument.sample.envelope, sustain_rate=instrument.release).registers
        codes.append(Code("when a note is let go: how fast it fades then", f"$ED${attack & 0x7F:02X}${sustain:02X}",
                          str(AT_KEY_OFF)))
    return codes


def stop_slide(volume: int) -> str:
    """The command that stops a slide of the volume, and sets that."""
    return f"{STOP_SLIDE}${volume:02X}"


def pan(speakers: Speakers) -> str:
    """The command that plays a channel in some speakers."""
    return f"y{PANS[speakers]}"


def number_codes(codes: list[list[Code]]) -> dict[str, int]:
    """The number for the commands of each code, together with those that have the same explanation."""
    explanations = dict.fromkeys(code.explanation for each in codes for code in each)
    commands = dict.fromkeys(code.commands for explanation in explanations for each in codes for code in each
                             if code.explanation == explanation)
    return {command: number for number, command in enumerate(commands, FIRST_CODE)}


def write_codes(codes: list[list[Code]]) -> list[str]:
    """The definitions, after comments that explain them."""
    explanations = {code.commands: code.explanation for each in codes for code in each}
    lines, explained = [], None
    for commands, number in number_codes(codes).items():
        if explanations[commands] != explained:
            explained = explanations[commands]
            lines.append(f"; run {explained}")
        lines.append(f"(!{number})[{commands}]")
    return lines


def restore_code(codes: list[Code]) -> Code | None:
    """The code of an instrument that only sets its envelope back when a note starts, if it has one."""
    return next((code for code in codes if code.commands == OWN_ENVELOPE), None)


def run_codes(codes: list[Code], numbers: dict[str, int], codes_before: list[list[Code]]) -> list[str]:
    """The commands that turn an instrument's codes on, and off what the instruments before it leave on.

    AddmusicK keeps one code for when a note starts, and one for later.
    """
    left_on = {_is_at_key_on(code) for each in codes_before for code in each} - {*map(_is_at_key_on, codes)}
    turn_off = {(True, False): NONE, (True,): NO_KEY_ON, (False,): NO_LATER}.get(tuple(sorted(left_on, reverse=True)))
    return [*([] if turn_off is None else [f"(!{FIRST_CODE},{turn_off})"]),
            *(f"(!{numbers[code.commands]},{code.when})" for code in codes)]


def _is_at_key_on(code: Code) -> bool:
    return code.when == str(AT_KEY_ON)


def slide_command(instrument: Instrument, slide: Slide, tick: float) -> str:
    ticks = min(round(slide.seconds / tick), LONGEST_SLIDE)
    return f"$E8${ticks:02X}${_volume(instrument, slide):02X}"


def _volume(instrument: Instrument, slide: Slide) -> int:
    return instrument.written_volume(instrument.volume * slide.share)
