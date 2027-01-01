"""A stored turn may modulate, but cannot restart its secular fade."""
import numpy as np
import pytest

from gen2smw.emulator import SNES_RATE
from gen2smw.instruments import sample
from gen2smw.volume import SAME, WINDOW


@pytest.mark.parametrize('motion', ['plain', 'tremolo', 'repeating'])
def test_loop_removes_the_fade_but_keeps_periodic_motion(motion):
    # Synthetic carrier/noise and decay; no song measurements.
    # The 0.5 s turn is the existing aperiodic loop duration (sample._period).
    period = .5
    time = np.arange(3 * SNES_RATE) / SNES_RATE
    rng = np.random.default_rng(0)
    carrier = np.tile(rng.normal(size=SNES_RATE // 2), 6)
    swing = 1 if motion == 'plain' else 1 + .5 * np.cos(2 * np.pi * time / period)
    wave = carrier * swing * np.exp(-3 * time)
    made = sample.make(wave, 3, hz=200, repeating=motion == 'repeating',
                       wobble=period if motion == 'tremolo' else None)
    assert made.loop is not None
    loop = made.wave[made.loop:]
    width = round(WINDOW * made.rate)
    # Compare against the same un-faded source phase, so real AM is not a jump.
    times = np.arange(made.loop, len(made.wave)) / made.rate
    wanted = np.interp(times, time, carrier * swing)
    power = lambda x: np.mean(x ** 2)
    change = lambda x: 10 * np.log10(power(x[-width:]) / power(x[:width]))
    assert abs(change(loop) - change(wanted)) < SAME
    if motion != 'plain':
        # Source-normalized level throughout the turn must also retain the dip.
        starts = range(0, len(loop) - width + 1, width)
        ratios = [10 * np.log10(power(loop[i:i+width]) / power(wanted[i:i+width])) for i in starts]
        assert np.ptp(ratios) < SAME
