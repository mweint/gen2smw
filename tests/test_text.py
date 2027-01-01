import io
import zipfile
from dataclasses import replace
from types import SimpleNamespace

from gen2smw import convert, text
from gen2smw.reading import vgm


def test_browser_zip_and_repeated_use(log, renders):
    upload = SimpleNamespace(to_bytes=lambda: vgm.write(log))
    for _ in range(2):
        with zipfile.ZipFile(io.BytesIO(convert.convert(upload, "test"))) as archive:
            assert len(archive.namelist()) == 2
            words = archive.read("test.txt").decode()
            assert '#path "test"' in words and '?' in words and 'y20' in words
            assert '/' not in words
            assert archive.read('test/tone1.brr')


def test_song_loop(log, renders):
    port = convert.make_port(replace(log, loop=0), 'repeat')
    assert port.text.count('/') == 1 and '?' not in port.text
    assert port.text.index('$F4$02') < port.text.index('/')


def test_repeat_phrases():
    a, b = "c8 d8 e8 f8", "r2"
    assert list(text._loops([[a, a, b, a]])) == ['\n#0', f'(1)[ {a} ]2', b, '(1)1']


def test_fractional_bend_one_tick_before_fade(song):
    from gen2smw.beat import Beat
    from gen2smw.lengths import Written
    from gen2smw.pitch import Bend, Pitch
    from gen2smw.volume import Change

    note = Written(song.parts[0], 0, 0, 12)
    pitch = Pitch((Bend(0, 60, 0), Bend(4, 60, 64)), None)
    volume = (Change(0, 0, 120), Change(5, 5, 80))
    words = text._note(note, pitch, volume, Beat(0.01, {}, 192, None), {}, None)
    assert '$EE$40 ^=1 $E8$05$50' in words
    assert '$DD' not in words
