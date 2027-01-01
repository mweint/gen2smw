"""DSP readback and synthetic round trips through the shared envelope."""
import numpy as np
from gen2smw.instruments import sample


def test_audition_follows_integer_adsr_into_the_quiet_tail():
    # DSP readback for $9F $5B at 25/300/325/350 ms, before key-off.
    # Counter phase may move a step by one period; .006 covers that readback.
    made = sample.Sample(b'', np.full(16, 10000.), 32000, 0, 27, 10)
    played = made.play(np.full(12000, 8.))
    heard = played[np.rint(np.array([.025, .300, .325, .350]) * 32000).astype(int)]
    np.testing.assert_allclose(heard / heard[0], np.array([1887, 450, 193, 33]) / 1887, atol=.006)


def test_one_envelope_fits_unwinds_holds_and_reaches_silence():
    positions = np.full(32000, 8.)
    flat = sample.Sample(b'', np.full(16, 10000.), 32000, 0, 0).play(positions)
    fading = sample.Sample(b'', np.full(16, 10000.), 32000, 0, 24).play(positions)
    np.testing.assert_allclose(flat[100:], flat[100])
    assert np.max(abs(fading[16000:])) == 0
    # Synthetic 200 Hz fixture; rate 24 decrements every 10 DSP samples.
    # Hardware recurrence: https://snes.nesdev.org/wiki/DSP_envelopes
    env, values = 2047, []
    for _ in range(32000 // 10):
        values.extend([env / 2047] * 10)
        env = max(0, env - 1 - ((env - 1) >> 8))
    wave = np.sin(2 * np.pi * 200 * np.arange(32000) / 32000) * values
    made = sample.make(wave, 1, hz=200)
    assert made.loop is not None
    heard = made.play(np.arange(32000) * made.rate / 32000)
    target, predicted = sample.levels(wave), sample.levels(heard)
    active = target > target.max() - sample.GONE
    difference = predicted[active] - target[active]
    assert np.sqrt(np.mean((difference - difference.mean()) ** 2)) <= sample.LEVEL
    # Synthetic held plateau followed by a fast volume fade: ADSR alone cannot
    # fit it. The fallback must keep a live loop for volume.py to turn down.
    relative = np.r_[np.zeros(20), np.linspace(0, -sample.GONE, 5)]
    fitted = sample._envelope(sample._envelopes(5 + len(relative))[:, 5:], relative, -sample.GONE, np.arange(1600) / 32000, np.zeros(1600))
    assert fitted is not None
    shape, rate, power = fitted
    assert np.all(sample._held((5 + np.arange(len(relative))) * sample.STEP, shape, rate) > 0)
    assert np.sqrt(np.mean((10 * np.log10(power) - relative) ** 2)) <= sample.LEVEL
