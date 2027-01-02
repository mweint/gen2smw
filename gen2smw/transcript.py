"""List the notes as they were read from the Genesis song, before any are changed to fit the SNES."""

import math

from .reading import drums, sn76489 as sn, ym2612 as ym
from .reading.song import Part, Song
from .reading.vgm import RATE

NAMES = "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
ROW = "{:>9}  {:>8}  {:<5} {:>5}  {:<8}  {:>8}  {}"


def _pitch(hz: float) -> float:
    """In semitones, where 69 is the A at 440 Hz."""
    return 69 + 12 * math.log2(hz / 440)


def _name(hz: float) -> str:
    octave, step = divmod(round(_pitch(hz)), 12)
    return f"{NAMES[step]}{octave - 1}"


def _channel(voice: int) -> str:
    return f"Square channel {voice - sn.VOICES.start + 1}" if voice in sn.VOICES else f"FM channel {voice + 1}"


def _decibels(part: Part, volume: int) -> float:
    if isinstance(part.source.patch, ym.Patch):
        return -ym.ATTENUATION_STEP * volume
    return 20 * math.log10(sn.VOLUMES[volume]) if sn.VOLUMES[volume] else -math.inf


def _row(part: Part, instrument: str) -> str:
    source = part.source
    minutes, seconds = divmod(part.start / RATE, 60)
    start, length = f"{int(minutes)}:{seconds:06.3f}", f"{part.held:.3f}"
    if isinstance(source, drums.Hit):
        return ROW.format(start, length, "", "", instrument, "", "" if source.speed == 1 else f"at {source.speed:.2f} speed").rstrip()
    first, *_ = heights = [hz for _, hz in source.pitches]
    levels = [_decibels(part, volume) for _, volume in source.volumes]
    moves = []
    if max(heights) > min(heights):
        moves.append(f"pitch moves {100 * _pitch(min(heights)) - 100 * _pitch(first):+.0f} to "
                     f"{100 * _pitch(max(heights)) - 100 * _pitch(first):+.0f} cents")
    if len(set(levels)) > 1:
        moves.append("volume goes to " + ("silence" if levels[-1] == -math.inf else f"{levels[-1]:.1f} dB"))
    pitched = source.patch != sn.Waveform.NOISE
    cents = 100 * (_pitch(first) - round(_pitch(first)))
    return ROW.format(start, length, _name(first) if pitched else "", f"{cents:+.0f}" if pitched else "", instrument,
                      f"{levels[0]:.1f}", ", ".join(moves)).rstrip()


def write(song: Song, title: str) -> str:
    instruments, channels = {}, {}
    for part in song.parts:
        source = part.source
        if isinstance(source, drums.Hit):
            name = f"drum {source.drum + 1}"
        elif isinstance(source.patch, ym.Patch):
            name = instruments.setdefault(source.patch, f"FM {len(instruments) + 1}")
        else:
            name = source.patch.value
        channels.setdefault((source.voice, isinstance(source, drums.Hit)), []).append(_row(part, name))
    lines = [title, "", "Times and lengths are in seconds, volumes in dB compared to the loudest that the channel can play."]
    if song.loop:
        lines.append(f"The song repeats from {song.loop.start / RATE:.3f} to {song.loop.stop / RATE:.3f} seconds.")
    for (voice, hits), rows in sorted(channels.items()):
        lines += ["", "Drum samples" + (f" on {_channel(voice)}" if voice != ym.DRUM_VOICE else "") if hits else _channel(voice),
                  ROW.format("start", "length", "note", "cents", "sound", "volume", "").rstrip(), *rows]
    return "\n".join(lines) + "\n"
