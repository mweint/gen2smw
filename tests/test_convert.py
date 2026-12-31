import io
import random
import zipfile
from dataclasses import replace

import numpy as np
import pytest
from build_vgm import A4, A5, DRUMS_ON, KEY_OFF, KEY_ON, SPEAKERS_ON, drum_hit, drum_samples, vgm_file, wait
from pyodide.ffi import JsBuffer

from gen2smw import convert as converting
from gen2smw.convert import _names, convert, make_port, record_as_loud
from gen2smw.instruments.instrument import Instrument
from gen2smw.instruments.sample import Sample, TooLoudError
from gen2smw.reading import vgm
from gen2smw.reading.song import Song
from gen2smw.reading.vibrato import Vibrato


def test_a_song_becomes_a_zip_with_its_text_and_samples() -> None:
    """Four bars at 120 BPM, with a drum on every beat."""
    drum = random.Random(1).randbytes(1000)
    beat = KEY_ON + drum_hit(len(drum)) + wait(0.127) + KEY_OFF + wait(0.26)
    bar = A4 + beat + A5 + beat + A4 + beat + A4 + beat
    song = vgm_file(drum_samples(drum) + DRUMS_ON + SPEAKERS_ON + bar * 4, loop=0)

    with zipfile.ZipFile(io.BytesIO(convert(JsBuffer(song), "my-song"))) as files:
        assert sorted(files.namelist()) == ["my-song.txt", "my-song/drum.brr", "my-song/tone.brr"]
        lines = files.read("my-song.txt").decode().splitlines()

    assert '    "tone.brr" $FF $E0 $B8 $01 $80 ; @30' in lines  # 24 samples per cycle
    assert "#0 @30 v102 o4 q4f l16 /" in lines
    assert "w255 t48" in lines
    assert "[[a8. r >a8. r <a8. r a8. r]]4" in lines
    assert "[[c]]16" in lines


def test_a_song_says_which_samples_were_changed_to_make_it_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    drum = random.Random(1).randbytes(4000)
    beat = KEY_ON + drum_hit(len(drum)) + wait(0.127) + KEY_OFF + wait(0.26)
    log = vgm.read(vgm_file(drum_samples(drum) + DRUMS_ON + SPEAKERS_ON + (A4 + beat) * 4, loop=0))

    whole = make_port(log, "my-song")
    monkeypatch.setattr(converting, "room_for_samples", lambda *_: sum(map(len, whole.samples.values())) - 200)
    fitted = make_port(log, "my-song")

    assert whole.cut == frozenset()
    assert fitted.cut == {"drum"}  # the tone has the same sample in both
    assert len(fitted.samples["drum"]) < len(whole.samples["drum"])
    assert fitted.samples["tone"] == whole.samples["tone"]


def test_instruments_with_the_same_sample_have_the_same_letter() -> None:
    low, high = (Instrument(Sample(bytes(number), 32000, 100, 0), 0x100, 0) for number in (9, 18))
    trembling = replace(low, vibrato=Vibrato(6.0, 20.0))
    assert _names(["tone", "drum", "tone"], [low, high, trembling], None) == ["tone", "drum", "tone2"]
    assert _names(["tone", "tone", "tone"], [low, high, trembling], None) == ["tonea", "toneb", "tonea2"]


def test_a_song_is_only_as_loud_as_the_snes_can_play_its_sounds(monkeypatch: pytest.MonkeyPatch) -> None:
    gains = []

    def record(_: Song, gain: float) -> float:
        gains.append(gain)
        if gain > gains[0] / 2:
            raise TooLoudError(gain / gains[0] * 2)
        return gain

    monkeypatch.setattr(converting, "record_song", record)
    noise = np.random.default_rng(1).normal(scale=0.05, size=(32000, 2))
    assert record_as_loud(Song(1, {}, ()), noise) == pytest.approx(gains[0] / 2)
