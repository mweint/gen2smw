import numpy as np

from gen2smw.instruments import sample


def test_a_note_that_drops_and_then_holds_still_sounds_after_a_second():
    time = (np.arange(60) + 0.5) / 60
    shape, sustain = sample.nearest(time, np.where(time < 2 / 60, 0.0, -6.0), 1 / (1 + np.arange(60)))
    played = 20 * np.log10(sample._held(time, shape, sustain))
    assert abs(played[-1] - played[0] + 6) < sample.LEVEL / 2
