import io
import zipfile
from dataclasses import replace
from types import SimpleNamespace

from gen2smw import convert, text
from gen2smw.reading import vgm


def test_browser_zip_and_repeated_use(log, renders):
    upload = SimpleNamespace(to_bytes=lambda: vgm.write(log))
    for _ in range(2):
        with zipfile.ZipFile(io.BytesIO(convert.convert(upload, "test")[0])) as archive:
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


def test_bars_that_only_come_together_are_one_phrase():
    assert list(text._loops([['a', 'b', 'c', 'a', 'b']])) == ['\n#0', '(1)[ a\nb ]1', 'c', '(1)1']


def test_a_bar_sets_what_another_bar_before_it_left_different(song):
    from gen2smw.beat import Beat
    from gen2smw.lengths import Written
    from gen2smw.pitch import Bend, Pitch
    from gen2smw.volume import Change

    notes = [Written(song.parts[0], i * 192, instrument, 192) for i, instrument in enumerate((0, 1, 1, 0, 1))]
    pitches = dict.fromkeys(notes, Pitch((Bend(0, 72, 0),), None))
    volumes = {n: (Change(0, 0, 100 + n.instrument),) for n in notes}
    a, b, c, d, e = text._phrases([notes], Beat(.01, {}, 192, None), 960, pitches, volumes, ())[0]
    assert a == d and b == c == e
    assert '@31' in b and 'v101' in b and '$DF' not in b


def test_credits_stay_in_quoted_fields(log, renders):
    tags = vgm.Tags('A"\n#0 ;', 'A Game', 'An Author')
    port = convert.make_port(replace(log, tags=tags), 'song')
    assert '#game "A Game"' in port.text and '#author "An Author"' in port.text
    assert port.text.count('#0') == 1


def test_credits_fit_whole_names_in_spc_fields():
    tags = vgm.Tags('A title of exactly thirty-two xx followed by more', 'é' * 16 + ' Game',
                    'First Composer, Second Composer, Third Composer')
    fields = text._credits(tags)
    assert '    #title "A title of exactly thirty-two xx"' in fields
    assert '    #game "' + 'é' * 16 + '"' in fields
    assert '    #author "First Composer, Second Composer"' in fields


def test_tempo_during_silence():
    assert text._rest(12, 84, [(36, 't48')]) == 'r8 t48 r4'


def test_each_bar_declares_its_compiler_state(song):
    from gen2smw.beat import Beat
    from gen2smw.lengths import Written
    from gen2smw.pitch import Bend, Pitch
    from gen2smw.volume import Change

    notes = [Written(part, i * 192, 0, 192) for i, part in enumerate(song.parts)]
    pitches = dict.fromkeys(notes, Pitch((Bend(0, 72, 0),), None))
    volumes = dict.fromkeys(notes, (Change(0, 0, 100),))
    bars, = text._phrases([notes], Beat(.01, {}, 192, None), 768, pitches, volumes, ())
    assert all('o5 c1' in bar for bar in bars)
    assert all('q7f' in bar for bar in bars)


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


def test_key_change_one_tick_before_fade(song):
    from gen2smw.beat import Beat
    from gen2smw.lengths import Written
    from gen2smw.pitch import Bend, Pitch
    from gen2smw.volume import Change

    note = Written(song.parts[0], 0, 0, 12)
    pitch = Pitch((Bend(0, 60, 0), Bend(4, 62, 0)), None)
    volume = (Change(0, 0, 120), Change(5, 5, 80))
    words = text._note(note, pitch, volume, Beat(0.01, {}, 192, None), {}, None)
    assert 'd=1' in words and words.count('$F4$01') == 2 and '$DD' not in words
    assert words.index('$F4$01') < words.index('o4')
    assert 'd=1 $E8$05$50 $F4$01' in words and words.endswith('q7f ^=2')


def test_square_notes_share_one_sample(renders):
    commands = [vgm.Command(0, vgm.SQUARE, 0, 508)]
    commands += [vgm.Command(i * vgm.RATE // 4, vgm.SQUARE, 1, v) for i, v in enumerate((1, 15, 5, 15))]
    port = convert.make_port(vgm.Log(tuple(commands), vgm.RATE), 'square')
    assert len(port.samples) == 1 and len(renders) == 2
    assert next(iter(port.samples.values()))[-9] & 3 == 3


def test_slide_and_volume_command_at_second_tick(song):
    from gen2smw.beat import Beat
    from gen2smw.lengths import Written
    from gen2smw.pitch import Bend, Pitch
    from gen2smw.volume import Change

    note = Written(song.parts[0], 0, 0, 24)
    pitch = Pitch((Bend(0, 60, 0), Bend(0, 65, 0, 12)), None)
    words = text._note(note, pitch, (Change(0, 0, 120), Change(1, 4, 80)), Beat(.01, {}, 192, None), {}, None)
    assert '$DD$00$0Af' in words and '=1 $DD' not in words


def test_slides_finish_before_the_next_tie():
    from gen2smw.pitch import Bend

    moves = [Bend(0, 58, 0, 32), Bend(32, 57, 0, 5), Bend(37, 60, 0, 192)]
    assert [steps for _, (_, steps) in text._moves(moves, [0, 12, 229])] == [30, 4, 190]


def test_fade_boundary_cannot_extend_a_gated_note(song):
    from gen2smw.beat import Beat
    from gen2smw.lengths import Written
    from gen2smw.pitch import Bend, Pitch
    from gen2smw.volume import Change

    note = Written(song.parts[0], 0, 0, 84, 1)
    changes = (Change(0, 0, 82), Change(30, 2, 95))
    words = text._note(note, Pitch((Bend(0, 60, 0),), None), changes, Beat(.01, {}, 192, None), {}, None)
    assert note.sounds == 33
    assert words.endswith('q7f ^=2 r=50')


def test_separated_pitch_changes_share_the_original_attack(song):
    from gen2smw.beat import Beat
    from gen2smw.lengths import Written
    from gen2smw.pitch import Bend, Pitch
    from gen2smw.volume import Change

    note = Written(song.parts[0], 0, 0, 24)
    bends = Pitch((Bend(0, 60, 0), Bend(4, 62, 0), Bend(16, 65, 0)), None)
    changes = (Change(0, 0, 120), Change(5, 4, 80), Change(17, 4, 100))
    words = text._note(note, bends, changes, Beat(.01, {}, 192, None), {}, None)
    assert words.count('$F4$01') == 2
    assert words.index('$F4$01') < words.index('o4')
    assert 'd=1' in words and 'f=1' in words and words.endswith('q7f ^=2')
    assert 'f=1 $E8$04$64 $F4$01' in words
    # A last-tick pitch closes legato at the chosen release, before the
    # section jump; the remaining tick is a rest and cannot retrigger.
    bends = Pitch((Bend(0, 60, 0), Bend(4, 62, 0), Bend(22, 65, 0)), None)
    words = text._note(note, bends, changes, Beat(.01, {}, 192, None), {}, None)
    assert words.endswith('$F4$01 r=1')


def test_notes_after_the_loop_start_declare_all_settings(song):
    """The song's end leaves another instrument, volume, vibrato and tremolo, whether or not a note is held across."""
    from gen2smw.beat import Beat
    from gen2smw.lengths import Written
    from gen2smw.pitch import Bend, Pitch
    from gen2smw.volume import Change

    plain, moving = Pitch((Bend(0, 60, 0),), None), Pitch((Bend(0, 60, 0),), (4, 32))
    for seam in (24, 48):  # inside the first note, and between two
        notes = [Written(song.parts[0], start, instrument, 48) for start, instrument in ((0, 0), (48, 0), (96, 1))]
        pitches = dict(zip(notes, (plain, plain, moving)))
        volumes = dict(zip(notes, ((Change(0, 0, 90),), (Change(0, 0, 90),), (Change(0, 0, 50, (0, 8, 32)),))))
        line, = text._phrases([notes], Beat(.01, {}, 192, slice(seam, 144)), 144, pitches, volumes, ())
        words = ' '.join(line)
        repeated = words.partition('/')[2].partition('@31')[0].split()
        assert {'@30', 'v90', 'y20', '$DF', '$FD', 'q7f', 'o4'} <= set(repeated)
