"""The notes as they are in the game."""

from gen2smw import transcript
from gen2smw.reading.song import read_song


def test_every_note_has_a_line_with_when_what_and_how_loud(log, renders):
    lines = transcript.write(read_song(log), "song").splitlines()
    assert lines[0] == "song"
    notes = [line.split() for line in lines[lines.index("FM channel 1") + 2:]]
    assert [note[0] for note in notes] == ["0:00.000", "0:00.500", "0:01.000", "0:01.500"]
    assert notes[1][1:] == ["0.250", "A3", "-1", "FM", "1", "-6.0"]
