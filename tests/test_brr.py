"""BRR loop quality is measured after hardware feedback, not just at encoding."""

import numpy as np
import pytest

from gen2smw.instruments import brr


def decode(data, state=(0, 0)):
    # Independent doubled-sample decoder, including header/nibble widths and clamp/wrap:
    # https://github.com/snes9xgit/snes9x/blob/master/apu/bapu/dsp/SPC_DSP.cpp#L630-L682
    last, before = state
    out = []
    for start in range(0, len(data), brr.BLOCK_BYTES):
        header = data[start]
        shift, filt = header >> 4, header >> 2 & 3
        for byte in data[start + 1:start + brr.BLOCK_BYTES]:
            for nibble in (byte >> 4, byte & 15):
                step = nibble - 16 if nibble & 8 else nibble
                value = (step << shift) >> 1 if shift <= 12 else step & ~0x7ff
                if filt == 1:
                    value += (last >> 1) + (-last >> 5)
                elif filt == 2:
                    value += last - (before >> 1) + (before >> 5) + (-3 * last >> 6)
                elif filt == 3:
                    value += last - (before >> 1) + (-13 * last >> 7) + (3 * (before >> 1) >> 4)
                value = max(-32768, min(32767, value)) * 2
                before, last = last, (value + 32768) % 65536 - 32768
                out.append(last // 2)
    return np.array(out), (last, before)


@pytest.mark.parametrize('period', [brr.BLOCK, brr.BLOCK * len(brr.FILTERS)])
def test_predictive_loop_is_clean_and_settles(period):
    # Synthetic sine: one period per block or one block per hardware filter.
    turn = brr.PEAK * np.sin(np.arange(period) * 2 * np.pi / period)
    wave = np.tile(turn, len(brr.FILTERS))
    loop = len(wave) - period
    data = brr.encode(wave, loop)
    offset = brr.HEADER + int.from_bytes(data[:brr.HEADER], 'little')
    assert data[offset] >> 2 & 3 != 0
    assert data[-brr.BLOCK_BYTES] & 3 == 3  # hardware END and LOOP flags
    attack, state = decode(data[brr.HEADER:offset])
    seen = set()
    while state not in seen:
        seen.add(state)
        played, following = decode(data[offset:], state)
        assert np.mean((played - turn) ** 2) < np.mean((attack - wave[:loop]) ** 2)
        if following == state:
            again, following = decode(data[offset:], following)
            assert np.array_equal(played, again)
            assert following == state
            break
        state = following
    else:
        pytest.fail('loop cycles between different turns')


@pytest.mark.parametrize('loop', [None, 0])
def test_key_on_discards_previous_voice_history(loop):
    wave = brr.PEAK * np.sin(np.arange(brr.BLOCK) * 2 * np.pi / brr.BLOCK)
    data = brr.encode(wave, loop)
    assert data[brr.HEADER] >> 2 & 3 == 0
    assert data[-brr.BLOCK_BYTES] & 3 == (1 if loop is None else 3)
    fresh, state = decode(data[brr.HEADER:])
    # Extreme even 16-bit samples in the DSP's doubled-sample history.
    reused, previous = decode(data[brr.HEADER:], (32766, -32768))
    assert np.array_equal(fresh, reused)
    assert state == previous


@pytest.mark.parametrize('last,before,wanted', [(16383, -16384, -1), (-16384, 16383, 0)])
def test_encoder_uses_hardware_overflow(last, before, wanted):
    # Filter 2 with opposite 15-bit history extremes exceeds the signed 16-bit clamp;
    # output doubling wraps its positive/negative limits to -1/0 in half-scale units.
    # SPC_DSP::decode_brr, linked above.
    block = brr._encoded_block([wanted], 2, min(brr.SHIFTS), last, before, np.inf)
    assert block.last == wanted
    assert block.error == 0
