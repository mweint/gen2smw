"""Record one FM patch or drum and make a SNES instrument of it.

Every sample is stored at full strength; the instrument's volume brings it back to how loud it is in the game.
"""

from __future__ import annotations

import math
from bisect import bisect
from collections import Counter
from dataclasses import replace
from functools import partial

import numpy as np

from gen2smw.emulator import SNES_RATE, render_drum, render_note
from gen2smw.instruments import slides as volume_slides
from gen2smw.instruments import tremolo as tremolos
from gen2smw.instruments.brr import BLOCK
from gen2smw.instruments.envelope import RATE_STEPS, Envelope
from gen2smw.instruments.instrument import SHORT_RING, Instrument, Keys
from gen2smw.instruments.listen import alone, furthest_off, game_levels, our_levels
from gen2smw.instruments.remembered import remembered
from gen2smw.instruments.sample import (
    AFTER_LOOP_START,
    BEST_LOOP,
    LOOP_CYCLES,
    LOOP_STARTS,
    LOUDEST,
    NO_FADE,
    RATE_RATIO,
    SHORTEST_LOOPED,
    WHOLE,
    Loop,
    Sample,
    decibels_per_second,
    fade_like,
    fade_rate,
    looped,
    quieter,
    repeated,
    whole,
)
from gen2smw.instruments.tremolo import Tremolo
from gen2smw.instruments.tuning import (
    HIGHEST_MULTIPLIER,
    HIT_PITCH,
    PITCH_TOLERANCE,
    REACH,
    hit_pitch,
    tune,
    tune_one_pitch,
)
from gen2smw.instruments.volume import GONE, STEP, last_above, levels
from gen2smw.reading import vgm
from gen2smw.reading.drums import Drum, Hit
from gen2smw.reading.fm_notes import Note, frequency, midi
from gen2smw.reading.vibrato import Vibrato

FASTEST = 4 * SNES_RATE  # Hz; how fast the S-DSP can play a sample
HELD = 1.0  # seconds of a note to record before letting go, unless the song has a longer one
RELEASE = 0.3  # seconds to record after letting go; what still rings by then is recorded in full
LONGEST_UNLOOPED = 0.99  # seconds; if a note is still loud by then, its sample gets a loop to save memory
SHORTEST_RING_HELD = 0.05  # seconds; hold a note at least this long to hear how it rings
LONGEST_RING = 2.0  # seconds to record after a note is let go if nothing cuts it off

# dB below the peak
LOUD = 20  # still loud enough to need a loop
SILENT = 36
SOFT = 6  # still getting there
ENDING = 10  # STEPs at the end of a note, over which its volume can still go up and down
LARGEST_CLIMB = 9  # how much louder a sound may get during its loop, which can only hold or fade
SHORTEST_SILENCE = 0.05  # seconds of a held note after the sound has stopped
SHORTEST_BEND = 0.03  # seconds that a note stays at a pitch for you to hear whether it's in tune
RELEASED = 12  # below where the note was let go: it no longer counts as sounding
SOFTER = 8  # the same for a short ring, which is played by holding the note: longer is too loud, shorter ends too soon

SMOOTHED = 2  # STEPs before and after each, for commands that follow a volume
BUZZ = 0.25  # seconds of a note to find out how often it repeats
REPEATS = 0.95  # how much alike two parts of a wave have to be
HIGHEST_BUZZ = 5000  # Hz
SAME_TURN = 0.01  # share that the speed of a wave may be off, because it's measured
DETUNED, MOST_DETUNED = 4, 20  # cents; less isn't heard, and more is something else
AGREE = 0.9  # how much the overtones have to have the same detune, from 0 to 1
LAST_WAVES = 64  # to remember
AFTER_CHANGE = 0.03  # seconds after the last change of a note's tone when a loop can start

DRUM_TOP = 0.8  # highest frequency to keep in a drum / its sample rate


def fm_instrument(notes: list[Note], tuning: float, gain: float, top: float,
                  loop: Loop = BEST_LOOP) -> Instrument | None:
    """Make an instrument for notes with the same patch and volume, recorded at their median pitch.

    `tuning` is the song's, `gain` turns the original up or down, and `top` is the highest frequency to keep.
    If it needs a loop, `loop` says which. Returns None if it gets louder again after the loop starts.
    """
    seconds = _seconds(notes)
    ringing = _ringing(_recorded(notes), float(np.median(seconds)), max(_longest_ring(notes), RELEASE))
    ring = _until_below(ringing, RELEASED)
    held_on = partial(_usual_instrument, notes, tuning, gain, top, loop, _until_below(ringing, SOFTER), lets_go=False)
    with_ring = partial(_usual_instrument, notes, tuning, gain, top, loop, ring, lets_go=True)
    if ring >= RELEASE:  # mostly you hear the ring, which can be nothing like the sound while it's held
        return with_ring()
    if ring < max(*seconds, SHORT_RING):
        return held_on()
    return min((instrument for instrument in (held_on(), with_ring()) if instrument),
               key=lambda instrument: furthest_off(instrument, notes, tuning, gain), default=None)


def _usual_instrument(notes: list[Note], tuning: float, gain: float, top: float, loop: Loop, ring: float,
                      lets_go: bool) -> Instrument | None:
    """The same for notes that ring for `ring` seconds. Either the recording lets go of its note, or it's held until then."""
    recorded = _recorded(notes)
    top = min(top, highest_top(notes, recorded.hz))
    seconds = _seconds(notes)
    usual, longest = float(np.median(seconds)), max(seconds)
    speedup = max(note.hz for note in notes) / recorded.hz  # the highest note uses up the sample fastest
    if lets_go:
        wave = render_note(recorded, usual, max(HELD, longest + ring) + RELEASE)
        made = _fm_sample(recorded, wave, longest + ring, 0.0, speedup, gain, top, loop)
    else:
        wave = _record(recorded, max(HELD, longest))
        made = _fm_sample(recorded, wave, longest, ring, speedup, gain, top, loop)
    if not made:
        return None
    sample, audible_samples, stops = made
    vibrato = vibrato_of(notes, ring, audible_samples / sample.rate)
    return Instrument(sample, *tune_to_notes(notes, tuning, recorded.hz, sample.rate, vibrato), audible_samples, ring,
                      stops=stops, vibrato=vibrato, recorded_hz=recorded.hz)


def looped_fm_instrument(notes: list[Note], tuning: float, gain: float, top: float, tremolo: Tremolo | None = None,
                         skipped: float = 0.0, envelope: Envelope | None = None,
                         loop: Loop = BEST_LOOP) -> Instrument | None:
    """The same with a loop, which can fade at one speed while a note is held and at another once it's let go.

    AddmusicK can add the tremolo, and the sample can leave out the first seconds. The envelope fades at the speed that
    fits best if it isn't given. Returns None if the loop doesn't fit.
    """
    recorded = _recorded(notes)
    top = min(top, highest_top(notes, recorded.hz))
    if tremolo:
        recorded = recorded.without("tremolo")
    longest, longest_ring = max(_seconds(notes)), _longest_ring(notes)
    wave = _record(recorded, max(HELD, longest))[round(skipped * SNES_RATE):]
    level = levels(wave)
    longest -= skipped
    stops = _stops(level, longest)
    loop = _after_changes(recorded, loop)
    is_heard = level[:round(LOOP_STARTS[-1] / STEP)].max() > level.max() - SILENT
    if not is_heard or not _can_loop(recorded, min(longest, stops), loop):
        return None
    sample = looped(wave, _turns(recorded, wave), min(longest, stops), gain, top, envelope, loop)
    if not sample:
        return None
    vibrato = vibrato_of(notes)
    instrument = Instrument(sample, *tune_to_notes(notes, tuning, recorded.hz, sample.rate, vibrato),
                            ring=_usual_short_ring(notes), stops=stops, tremolo=tremolo, vibrato=vibrato,
                            recorded_hz=recorded.hz)
    held = [seconds for seconds in _seconds(notes) if seconds < stops]
    if not held or longest_ring <= SHORT_RING:
        return instrument
    usual = max(float(np.median(held)), SHORTEST_RING_HELD)
    ringing = levels(render_note(recorded, usual, usual + longest_ring))[round(usual / STEP):]
    release = fade_rate(ringing, level.max() - GONE, range(1, len(RATE_STEPS)))
    ring = min((level.max() - GONE - ringing[0]) / decibels_per_second(release), longest_ring)
    if ring <= SHORT_RING:
        return instrument
    vibrato = vibrato_of(notes, ring)
    multiplier, raised, has_one_pitch, keys = tune_to_notes(notes, tuning, recorded.hz, sample.rate, vibrato)
    return replace(instrument, multiplier=multiplier, raised=raised, has_one_pitch=has_one_pitch, keys=keys,
                   ring=ring, release=release, vibrato=vibrato)


def fading_fm_instrument(notes: list[Note], tuning: float, gain: float, top: float, tremolo: Tremolo | None = None,
                         loop: Loop = BEST_LOOP) -> Instrument | None:
    """The same with the envelope that follows the longest note best. It can fade at one speed first and then at another.

    That's better than volume slides, because the S-DSP does it by itself. AddmusicK has to work for a slide.
    """
    steady = looped_fm_instrument(notes, tuning, gain, top, tremolo, envelope=NO_FADE, loop=loop)
    if not steady:
        return None
    longest, game = _longest_held(notes)
    game = game + 20 * np.log10(gain)
    loops_after = steady.sample.loop / steady.speed(midi(longest.hz) - tuning) / SNES_RATE
    envelope, louder = fade_like(game - our_levels(steady, longest, tuning), game, loops_after)
    fading = looped_fm_instrument(notes, tuning, gain, top, tremolo, envelope=envelope, loop=loop)
    return replace(fading, sample=quieter(fading.sample, -louder)) if fading else None


def sliding_fm_instrument(notes: list[Note], tuning: float, gain: float, top: float,
                          tremolo: Tremolo | None = None, loop: Loop = BEST_LOOP) -> Instrument | None:
    """The same with volume slides, for a sound that gets louder and softer while it's held."""
    longest, game, looping = _to_follow(notes, tuning, gain, top, tremolo, loop)
    # AddmusicK only runs one command at a time while a note plays. That's a second slide or a release.
    options = [(option, count) for instrument in looping
               for option, count in ((instrument, 1 if instrument.release else 2),
                                     (replace(instrument, release=None, ring=_usual_short_ring(notes)), 2))]
    sliding = [replace(option, slides=volume_slides.fit(game, our_levels(option, longest, tuning), count))
               for option, count in dict.fromkeys(options)]
    return min((instrument for instrument in sliding if instrument.loudest <= LOUDEST),
               key=lambda instrument: furthest_off(instrument, notes, tuning, gain), default=None)


def corrected_fm_instrument(notes: list[Note], tuning: float, gain: float, top: float,
                            tremolo: Tremolo | None = None, loop: Loop = BEST_LOOP) -> Instrument | None:
    """The same if each note has commands of its own that make it louder and softer, wherever two slides can't."""
    longest, game, looping = _to_follow(notes, tuning, gain, top, tremolo, loop)
    corrected = []
    for instrument in looping:
        off = game - our_levels(instrument, longest, tuning)
        off[game < game.max() - GONE] = off[game >= game.max() - GONE].min()
        smooth = np.convolve(np.pad(off, SMOOTHED, "edge"), np.ones(2 * SMOOTHED + 1) / (2 * SMOOTHED + 1), "valid")
        points = tuple((float(step * STEP), float(smooth[step] - smooth.max())) for step in range(0, len(smooth), SMOOTHED))
        corrected.append(replace(instrument, sample=quieter(instrument.sample, -smooth.max()), correction=points))
    return min((instrument for instrument in corrected if instrument.loudest <= LOUDEST),
               key=lambda instrument: furthest_off(instrument, notes, tuning, gain), default=None)


def _to_follow(notes: list[Note], tuning: float, gain: float, top: float, tremolo: Tremolo | None,
               loop: Loop) -> tuple[Note, np.ndarray, list[Instrument]]:
    """The longest note, how loud it is, and the instruments with a loop to make as loud as that."""
    longest, game = _longest_held(notes)
    game = game + 20 * np.log10(gain)
    swells_until = (game > game.max() - SOFT).argmax() * STEP
    skipped = swells_until if swells_until > LOOP_STARTS[-1] else 0.0
    evenly = np.linspace(game.max(), game[-ENDING:].max(), len(game))
    looping = [looped_fm_instrument(notes, tuning, gain, top, tremolo, skipped, envelope, loop)
               for envelope in (None, Envelope(sustain_rate=fade_rate(evenly, -math.inf)))]
    return longest, game, [instrument for instrument in looping if instrument]


def tremolo_of(notes: list[Note]) -> Tremolo | None:
    """AddmusicK's tremolo that sounds like the chip's, if the notes have that."""
    longest, game = _longest_held(notes)
    return tremolos.fit(game, longest.tremolo_hz) if longest.tremolo_hz else None


def borrowed(instrument: Instrument, notes: list[Note], tuning: float) -> Instrument | None:
    """The instrument that was made for other notes, tuned to these. None if they're too high or long for its sample."""
    recorded_hz, rate = instrument.recorded_hz, instrument.sample.rate
    if _is_too_high(notes, recorded_hz, rate):
        return None
    vibrato = vibrato_of(notes, instrument.ring, instrument.audible_samples / rate)
    multiplier, raised, has_one_pitch, keys = tune_to_notes(notes, tuning, recorded_hz, rate, vibrato)
    if multiplier > HIGHEST_MULTIPLIER:
        return None
    tuned = replace(instrument, multiplier=multiplier, raised=raised, has_one_pitch=has_one_pitch, keys=keys,
                    vibrato=vibrato)
    ends_early = any(seconds + tuned.ring > tuned.ends_after(midi(note.hz) - tuning)
                     for seconds, note in zip(_seconds(notes), notes))
    return None if ends_early else tuned


def _longest_held(notes: list[Note]) -> tuple[Note, np.ndarray]:
    """The recorded note as if it were held as long as the longest one, and how loud it is until it's let go.

    If the longest one slides far, it's that one.
    """
    longest, recorded = max(notes, key=lambda note: note.end - note.start), _recorded(notes)
    if not longest.slides_far:
        longest = replace(recorded, end=recorded.start + longest.end - longest.start)
    longest = alone(replace(longest, cut=longest.end))
    return longest, game_levels(longest)


def _recorded(notes: list[Note]) -> Note:
    """The note to record for some: the one with the median pitch, with every change that comes in any of them."""
    middle = _middle(notes).where_it_stays()
    most = max(notes, key=lambda note: len(note.changes)).where_it_stays()
    return middle.with_changes_of(most).without("vibrato")  # AddmusicK adds it


def _longest_ring(notes: list[Note]) -> float:
    """The most seconds that one of them can ring before the next sound in its voice."""
    return min(max(note.cut - note.end for note in notes) / vgm.RATE, LONGEST_RING)


def vibrato_of(notes: list[Note], ring: float = 0.0, audible: float = math.inf) -> Vibrato | None:
    """What the notes have in common, or None if you don't hear a full turn of it in any of them.

    They also ring for `ring` seconds after they're let go if nothing cuts them off, up to `audible` after their start.
    """
    vibrato = next((note.vibrato for note in notes if note.vibrato), None)
    if not vibrato:
        return None
    until_cut = max(min(note.end + ring * vgm.RATE, note.cut) - note.start for note in notes) / vgm.RATE
    return vibrato if max(*_seconds(notes), min(until_cut, audible) - vibrato.wait) >= 1 / vibrato.hz else None


def _all_vibratos(notes: list[Note], shared: Vibrato | None) -> list[Vibrato]:
    """The one that they share, and those that the game makes for each note."""
    own = [vibrato for note in notes for vibrato in (note.own_vibrato, *(later for _, later in note.later_vibratos))]
    return [vibrato for vibrato in (shared, *own) if vibrato]


def drum_instrument(drum: Drum, hits: list[Hit], gain: float, top: float) -> Instrument:
    """Make an instrument for a drum, recorded at the speed of its fastest hits.

    The Genesis doesn't smooth its samples, which is what makes the drums bright.
    """
    seconds, top = len(drum.samples) / drum.rate, min(top, DRUM_TOP * drum.rate)
    if drum.repeats:
        wave = render_drum(drum, times=3)
        sample = repeated(_second_turn(wave, seconds), seconds, gain, top)
    else:
        wave = render_drum(drum)
        sample = whole(wave, seconds, gain, top)
    uses = Counter(round(hit_pitch(speed)) for hit in hits for _, speed in hit.speeds)
    rates = {pitch: sample.rate * 2 ** ((pitch - HIT_PITCH) / 12) for pitch in uses}
    multiplier, raised = tune(rates, uses, HIT_PITCH)
    has_one_pitch = len(uses) == 1 and not any(hit.later_speeds for hit in hits)
    return Instrument(sample, multiplier, raised, has_one_pitch,
                      audible_samples=math.inf if drum.repeats else _samples_until_gone(levels(wave), sample))


def _second_turn(wave: np.ndarray, seconds: float) -> np.ndarray:
    """One turn of a sound that repeats after so many seconds. The first one doesn't have the end of one before it."""
    size = seconds * SNES_RATE
    count = math.ceil(size)
    return np.interp(size * (1 + np.arange(count) / count), np.arange(len(wave)), wave)


def fades_out(notes: list[Note]) -> bool:
    """Whether these notes, which share a patch, get too quiet to need a loop."""
    middle = _middle(notes)
    longest = max(_seconds(notes))
    return not _needs_loop(middle, levels(_record(middle, max(HELD, longest))), longest, BEST_LOOP)


def buzzes(notes: list[Note]) -> bool:
    """Whether an envelope restarts these notes, which share a patch, so fast that it makes the pitch and not the key."""
    middle = _middle(notes).where_it_stays()
    return middle.patch.repeats and abs(_turns(middle, _record(middle, HELD)) / middle.hz - 1) > SAME_TURN


def _turns(note: Note, wave: np.ndarray) -> float:
    """How often the wave repeats, in Hz. It's the note's pitch, unless an envelope restarts it at another speed."""
    if not note.patch.repeats:
        return note.hz * _detune(wave, note.hz)
    piece = wave[-round((RELEASE + BUZZ) * SNES_RATE):-round(RELEASE * SNES_RATE)]
    alike = np.fft.irfft(abs(np.fft.rfft(piece, 2 * len(piece))) ** 2)[:len(piece) // 2]
    alike /= alike[0] * (1 - np.arange(len(alike)) / len(piece)) + 1e-12  # 1 if it's the same so many samples later
    if alike[round(SNES_RATE / note.hz)] > REPEATS:
        return note.hz
    lags = np.flatnonzero((alike[1:-1] > REPEATS) & (alike[1:-1] >= alike[:-2]) & (alike[1:-1] >= alike[2:])) + 1
    lags = lags[lags >= SNES_RATE / HIGHEST_BUZZ]
    if not len(lags):
        return note.hz
    turns = np.round(lags / lags[0])
    return SNES_RATE * float(turns @ turns) / float(lags @ turns)


@remembered(LAST_WAVES)
def _detune(wave: np.ndarray, hz: float) -> float:
    """How many times higher the chip plays a note than it says, if you can hear that.

    Each operator can be a bit higher or lower. If they are on different sides, the note is in the middle.
    """
    wave, turns = wave[:-round(RELEASE * SNES_RATE)], LOOP_CYCLES * SNES_RATE / hz
    later = round(turns)  # samples
    window = np.hanning(len(wave) - later)
    first, second = np.fft.rfft(wave[:-later] * window), np.fft.rfft(wave[later:] * window)
    share = np.fft.rfftfreq(len(window))
    power = abs(first * second) * (share * turns < 0.5 / (2 ** (MOST_DETUNED / 1200) - 1))
    if not power.any():
        return 1.0
    # How much further each overtone is that much later than if it had made whole turns
    further = np.angle(second * first.conj() * np.exp(-2j * np.pi * share * (later - turns))) / (2 * np.pi)
    detune = (power @ (share * further)) / (power @ share ** 2) / turns
    agree = abs(power @ np.exp(2j * np.pi * (further - detune * share * turns))) / power.sum()
    return 1 + detune if agree > AGREE and abs(detune) >= 2 ** (DETUNED / 1200) - 1 else 1.0


def semitone(note: Note, tuning: float) -> int:
    """The nearest MIDI note in the song's tuning."""
    return round(midi(note.hz) - tuning)


def pitch_ranges(notes: list[Note], starts: list[int], tuning: float) -> dict[Note, int]:
    """Which range each note is in, by number, if they start at these semitones.

    A range is several if its notes slide so far in other directions that AddmusicK can't play them all.
    """
    ranges, last_start, low = {}, 0, 0.0
    in_order = sorted(notes, key=lambda note: (bisect(starts, semitone(note, tuning)), min(hz for _, hz in note.pitches)))
    number = -1
    for note in in_order:
        start, pitches = bisect(starts, semitone(note, tuning)), [hz for _, hz in note.pitches]
        if start != last_start or max(pitches) > low * 2 ** (REACH / 12):
            number, last_start, low = number + 1, start, min(pitches)
        ranges[note] = number
    return ranges


def _fm_sample(note: Note, wave: np.ndarray, longest: float, ring: float, speedup: float, gain: float, top: float,
               loop: Loop) -> tuple[Sample, float, float] | None:
    """The sample, how many of its samples it takes to be GONE, and the seconds until the sound suddenly stops.

    It has a loop if it doesn't fade out. If that can't work because it gets louder again, this returns None.

    `wave` is the recording of `note`. The notes are up to `longest` seconds long, then ring, and play it up to
    `speedup` times as fast.
    """
    level = levels(wave)
    loop = _after_changes(note, loop)
    if _needs_loop(note, level, longest, loop):
        stops = _stops(level, longest)
        climb = _climb(level[round(note.last_change / vgm.RATE / STEP):], longest)
        if climb > LARGEST_CLIMB or not _can_loop(note, min(longest, stops), loop):
            return None
        sample = looped(wave, _turns(note, wave), min(longest, stops), gain, top, loop=loop)
        return (sample, math.inf, stops) if sample else None
    changes = note.last_change and not _can_loop(note, longest, loop)
    never_loops = note.operator_pitches or changes or loop == WHOLE
    sounding = (longest if never_loops else min(longest, LONGEST_UNLOOPED)) + ring
    sample = whole(wave, min(last_above(level, SILENT) * STEP, sounding * speedup), gain, top)
    return sample, _samples_until_gone(level, sample), math.inf


def _stops(level: np.ndarray, longest: float) -> float:
    """When a sound is suddenly gone, or infinity if notes of up to `longest` seconds don't get there."""
    stops = (last_above(level[:round(longest / STEP) + 1], SILENT) + 1) * STEP
    return stops if stops < longest - SHORTEST_SILENCE else math.inf


def highest_top(notes: list[Note], recorded_hz: float) -> float:
    """The highest frequency to keep in a sample, so that the S-DSP can still play it as high as the notes go."""
    rate = FASTEST * recorded_hz / _highest(notes)
    return (rate - BLOCK / 2 * recorded_hz) / RATE_RATIO  # a loop is up to half a block longer for each turn


def _highest(notes: list[Note]) -> float:
    """The highest pitch that notes go to, in Hz. A vibrato can add most of a semitone."""
    return max(hz for note in notes for _, hz in note.pitches) * 2 ** (1 / 12)


def _is_too_high(notes: list[Note], recorded_hz: float, rate: float) -> bool:
    """Whether they go higher than the S-DSP can play a sample."""
    return rate * _highest(notes) / recorded_hz > FASTEST


def tune_to_notes(notes: list[Note], tuning: float, recorded_hz: float, rate: float,
                  vibrato: Vibrato | None = None) -> tuple[int, int, bool, Keys]:
    """Tune an instrument to its notes, which share this vibrato.

    Returns the same as tune(), whether they all have one pitch, and the keys.
    """
    uses = Counter(semitone(note, tuning) for note in notes)
    cents = min((vibrato.cents for vibrato in _all_vibratos(notes, vibrato)), default=0.0)
    if len(uses) == 1 and all(len(note.pitches) == 1 for note in notes):
        multiplier, raised = tune_one_pitch(rate * (_middle(notes).hz / recorded_hz), cents)
        return multiplier, raised, True, frozenset([HIT_PITCH + raised])
    bent = {semitone(note, tuning) for note in notes if len(note.pitches) > 1}  # bends are written from notes in tune
    rates = {pitch: rate * ((frequency(pitch + tuning) if pitch in bent else _true_hz(pitch, notes, tuning))
                            / recorded_hz) for pitch in uses}
    pitches = [midi(hz) - tuning for note in notes for _, hz in note.pitches]
    bends = {pitch: rate * frequency(pitch + tuning) / recorded_hz for note in notes for pitch in _bends(note, tuning)}
    multiplier, raised = tune(rates, uses, math.ceil(max(pitches)), cents, math.floor(min(pitches)), bends)
    return multiplier, raised, False, frozenset(pitch + raised for pitch in uses)


def _bends(note: Note, tuning: float) -> set[float]:
    """The pitches between semitones that it has for long enough to hear."""
    ends = [*(time for time, _ in note.pitches[1:]), note.end]
    pitches = [midi(hz) - tuning for (time, hz), end in zip(note.pitches, ends) if end - time > SHORTEST_BEND * vgm.RATE]
    return {round(pitch, 2) for pitch in pitches if abs(pitch - round(pitch)) > PITCH_TOLERANCE}


def _true_hz(pitch: int, notes: list[Note], tuning: float) -> float:
    """How high the notes on a semitone are. The chip can't play them exactly in tune.

    Those further from it, as for a vibrato that isn't around its note, are written as bends from notes in tune.
    """
    pitches = [midi(note.hz) for note in notes if semitone(note, tuning) == pitch]
    close = [own for own in pitches if abs(own - tuning - pitch) <= PITCH_TOLERANCE]
    return frequency(float(np.median(close)) if close else pitch + tuning)


def _record(note: Note, held: float) -> np.ndarray:
    return render_note(note, held, held + RELEASE)


def _needs_loop(note: Note, level: np.ndarray, longest: float, loop: Loop) -> bool:
    """Whether notes of up to `longest` seconds need a loop, because they're still loud when the sample has to end."""
    if not _can_loop(note, longest, loop):
        return False
    still_to_come = level[round(min(longest, LONGEST_UNLOOPED) / STEP):round(longest / STEP) + 1]
    return still_to_come.max() > level.max() - LOUD


def _can_loop(note: Note, longest: float, loop: Loop) -> bool:
    """Whether the loop fits in `longest` seconds.

    If the operators have their own pitches it never does: the wave doesn't repeat, so it would sound different.
    """
    earliest = LOOP_STARTS[0] if loop.start is None else loop.start
    shortest = max(SHORTEST_LOOPED, (LOOP_CYCLES + 1) / note.hz, earliest + AFTER_LOOP_START)
    repeats = note.patch.is_timed or not note.instruments[-1].operator_pitches
    return repeats and longest > shortest


def _after_changes(note: Note, loop: Loop) -> Loop:
    """A loop that starts after the last change of the note's tone, if there is one."""
    settled = note.last_change / vgm.RATE + AFTER_CHANGE
    return loop if not note.last_change or (loop.start or 0) > settled else replace(loop, start=settled)


def _climb(level: np.ndarray, longest: float) -> float:
    """How many dB a sound gets louder after it was softer, once every loop has started."""
    looping = np.maximum(level[round(LOOP_STARTS[-1] / STEP):round(longest / STEP)], level.max() - GONE)
    return float((looping - np.minimum.accumulate(looping)).max(initial=0))


def _samples_until_gone(level: np.ndarray, sample: Sample) -> float:
    return (last_above(level, GONE) + 1) * STEP * sample.rate


def _ringing(note: Note, held: float, longest: float) -> np.ndarray:
    """How loud a note that was held this long is after that, compared with then. It's silent if it was before."""
    held = max(held, SHORTEST_RING_HELD)
    level = levels(render_note(note, held, held + longest))
    ringing = level[round(held / STEP) - 1:]
    return ringing - ringing[0] if ringing[0] > level.max() - SILENT else np.array([0.0, -math.inf])


def short_ring(note: Note, held: float, notes: list[Note]) -> float:
    """Seconds that a note goes on for after it was held this long, before the next sound of any of these cuts it off."""
    return _until_below(_ringing(note, held, min(_longest_ring(notes), RELEASE)), SOFTER)


def _usual_short_ring(notes: list[Note]) -> float:
    return short_ring(_recorded(notes), float(np.median(_seconds(notes))), notes)


def _until_below(ringing: np.ndarray, decibels: float) -> float:
    """Seconds until it's this much softer, or as long as there is."""
    fallen = np.flatnonzero(ringing < -decibels)
    return float(fallen[0] if len(fallen) else len(ringing) - 1) * STEP


def _middle(notes: list[Note]) -> Note:
    """The note with the median pitch."""
    return sorted(notes, key=lambda note: note.hz)[len(notes) // 2]


def _seconds(notes: list[Note]) -> list[float]:
    """How long each note is held."""
    return [(note.end - note.start) / vgm.RATE for note in notes]
