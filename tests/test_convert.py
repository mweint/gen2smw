import io
import random
import zipfile

from build_vgm import A4, A5, DRUMS_ON, KEY_OFF, KEY_ON, SPEAKERS_ON, drum_hit, drum_samples, vgm_file, wait
from pyodide.ffi import JsBuffer

from gen2smw.convert import convert


def test_a_song_becomes_a_zip_with_its_text_and_samples() -> None:
    """Four bars at 120 BPM, with a drum on every beat."""
    drum = random.Random(1).randbytes(1000)
    beat = KEY_ON + drum_hit(len(drum)) + wait(0.137) + KEY_OFF + wait(0.25)
    bar = A4 + beat + A5 + beat + A4 + beat + A4 + beat
    song = vgm_file(drum_samples(drum) + DRUMS_ON + SPEAKERS_ON + bar * 4, loop=0)

    with zipfile.ZipFile(io.BytesIO(convert(JsBuffer(song), "my-song"))) as files:
        assert sorted(files.namelist()) == ["my-song.txt", "my-song/drumb.brr", "my-song/tonea.brr"]
        lines = files.read("my-song.txt").decode().splitlines()

    assert '    "tonea.brr" $FF $E0 $B8 $01 $00 ; @30' in lines  # 16 samples per cycle
    assert '"tonea = @30 v80 o4 q4f"' in lines
    assert "w255 t48" in lines
    assert "[[a8. r >a8. r <a8. r a8. r]]4" in lines
    assert "[[c]]16" in lines
