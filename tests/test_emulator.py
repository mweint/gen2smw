import gme
import numpy as np
import pytest
from pyodide.ffi import JsBuffer

from gen2smw.emulator import render_note
from gen2smw.reading import fm_notes, vgm
from gen2smw.reading.fm_notes import Note
from gen2smw.reading.ym2612 import Patch


def test_the_emulator_gets_the_same_note(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = []

    def render(file: bytes, rate: int, length: int) -> JsBuffer:
        sent.append(file)
        return JsBuffer(np.zeros(2 * length))

    monkeypatch.setattr(gme, "render", render)
    # Attenuation is second. The loudest operator you hear has 0, because the note's own is taken out.
    operators = ((1, 20, 2, 3, 4, 5, 6), (7, 0, 8, 9, 10, 11, 12),
                 (13, 30, 14, 15, 16, 17, 18), (19, 5, 21, 22, 23, 24, 25))
    patch = Patch(algorithm=4, feedback=5, vibrato=2, tremolo=1, operators=operators)
    render_note(Note(3, 0, 0, ((0, 440.0),), 4, patch, attenuation=9, lfo=8), held=0.5, seconds=1)

    [note] = fm_notes.read(vgm.read(sent[0]))
    assert (note.patch, note.attenuation, note.octave, note.lfo) == (patch, 9, 4, 8)
    assert note.hz == pytest.approx(440, rel=0.001)
    assert note.end / vgm.RATE == pytest.approx(0.5, rel=0.001)
