"""Write the codes that AddmusicK runs by itself when a note starts, a while later, or when it's let go."""

from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.slides import Slide

FIRST_CODE = 800
AT_KEY_ON, LATER, AT_KEY_OFF, NEVER = -1, 1, 3, 0  # when to run a code
OWN_ENVELOPE = "$F4$09"  # the command for it
LONGEST_SLIDE = 255  # ticks


class Code(NamedTuple):
    explanation: str
    commands: str
    when: str


def instrument_codes(instrument: Instrument, tick: float, others_release: bool) -> list[Code]:
    """What to run for an instrument. `others_release` is whether its channels have instruments with a release."""
    codes = []
    if instrument.slides:
        start, first, *later = instrument.slides
        restore = f"{OWN_ENVELOPE} " if instrument.release or others_release else ""
        codes.append(Code("when a note starts: its volume, and where that slides to",
                          f"{restore}v{_volume(instrument, start)} {_slide(instrument, first, tick)}", str(AT_KEY_ON)))
        codes += [Code("later in a note: where the volume slides to then", _slide(instrument, slide, tick),
                       f"{LATER},={round(slide.start / tick)}") for slide in later]
    elif instrument.release:
        codes.append(Code("when a note starts: back to its instrument's own envelope", OWN_ENVELOPE, str(AT_KEY_ON)))
    if instrument.release:
        attack, sustain = replace(instrument.sample.envelope, sustain_rate=instrument.release).registers
        codes.append(Code("when a note is let go: how fast it fades then", f"$ED${attack & 0x7F:02X}${sustain:02X}",
                          str(AT_KEY_OFF)))
    return codes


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


def run_codes(codes: list[Code], numbers: dict[str, int]) -> list[str]:
    """The commands that turn an instrument's codes on, or off if it has none."""
    return [f"(!{numbers[code.commands]},{code.when})" for code in codes] or [f"(!{FIRST_CODE},{NEVER})"]


def _slide(instrument: Instrument, slide: Slide, tick: float) -> str:
    ticks = round(slide.seconds / tick)
    if ticks > LONGEST_SLIDE:
        raise ValueError("a sound gets louder or softer for too long, which isn't supported")
    return f"$E8${ticks:02X}${_volume(instrument, slide):02X}"


def _volume(instrument: Instrument, slide: Slide) -> int:
    return round(instrument.volume * slide.share)
