"""Synthetic recordings: the loop follows repetition, not merely the note label."""
import numpy as np
import pytest

from gen2smw.emulator import SNES_RATE
from gen2smw.instruments import sample


@pytest.mark.parametrize('hz', [40, 437])  # low and fractional-sample periods; no song fixtures
@pytest.mark.parametrize('kind', ['harmonic', 'noise', 'inharmonic'])
def test_loop_requires_a_repeating_recording(hz, kind):
    time = np.arange(SNES_RATE) / SNES_RATE
    # A half-frequency operator must still fit the old two-cycle loop.
    wave = np.sin(np.pi * hz * time)
    if kind == 'noise':
        wave = np.random.default_rng(0).normal(size=len(time))
    elif kind == 'inharmonic':
        wave += np.sin(2 * np.pi * hz * np.sqrt(2) * time)
    wave *= np.exp(-time)  # a harmonic decay is not aperiodicity
    made = sample.make(wave, len(time) / SNES_RATE, hz=hz)
    assert made.loop is not None
    turn = (len(made.wave) - made.loop) / made.rate
    # Warren et al. (2001), doi:10.3758/BF03200511: 0.5 s is outside motorboating.
    assert turn == pytest.approx(2 / hz if kind == 'harmonic' else 0.5)
