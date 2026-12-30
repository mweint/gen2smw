import pytest

from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.sample import Sample
from gen2smw.reading.drums import Hit
from gen2smw.score.arrange import arrange


@pytest.mark.parametrize(("powers", "order"), [
    ([1, 5, 3, 4, 6, 7], [0, 1, 2, 3, 4, 5]),
    ([4, 5, 1, 3, 6, 7, 8], [0, 1, 3, 4, 5, 6, 2]),
    ([4, 5, 1, 3, 2, 6, 7, 8], [0, 1, 3, 5, 6, 7, 4, 2]),
])
def test_sound_effects_cut_into_the_quietest_parts(powers: list[float], order: list[int]) -> None:
    instruments = [Instrument(Sample(b"", 32000, 255, 0, power), 0x0400, 0) for power in powers]
    played = {voice: [(Hit(0, 1000, voice), voice)] for voice in range(len(powers))}
    assert list(arrange(played, instruments, 1.0)) == order
