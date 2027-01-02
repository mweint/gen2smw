# gen2smw

Turn a Sega Genesis song into a song for Super Mario World.

**Use it here: https://mweint.github.io/gen2smw/**

1. Drop in a `.vgm` or `.vgz` file.
2. Wait a minute or two, then press Download the song. You get a zip with an AddmusicK song (`.txt`) and a folder of samples (`.brr`).
3. Put the `.txt` in AddmusicK's `music` folder and the samples folder in `samples`.

The Raw transcription button next to it lists every note as it was read from the Genesis song.

Everything runs in your browser. Your song isn't uploaded anywhere.

## What it can't do

- The SNES plays eight voices at once, and the Genesis ten. Where a song needs more than eight, the quietest are left out.
- Some songs are too big for the SNES's sound memory. You still get the song, but AddmusicK will say that it doesn't fit.

If it can't read your file at all, it'll tell you why.

I've only tried it on ToeJam & Earl so far, so expect some surprises with other games.

## How the code is laid out

`gen2smw/` is the converter, in Python. `convert.py` runs its steps, and each step has a file or a folder:

| Step | Where | What it does |
| --- | --- | --- |
| 1 | `reading/` | Finds the notes and drum hits in the file |
| 2 | `beat.py` | Finds the tempo and puts the notes on the beat |
| 3 | `instruments/` | Records each Genesis instrument and makes a SNES sample of it |
| 4 | `channels.py` | Gives every note a SNES channel |
| | `bars.py` | Finds the bars that are the same music, so that steps 5 to 7 play each of their notes one way |
| 5 | `lengths.py` | Chooses how long each note is written |
| 6 | `volume.py` | Sets each note's volume, fades and tremolo |
| 7 | `pitch.py` | Sets each note's slides and vibrato |
| 8 | `text.py` | Writes the AddmusicK text, with what repeats written once |

`emulator.py` plays the song and its instruments, so that the converter can hear what they sound like.

`index.html` and `web/` are the page. It runs the converter with [Pyodide](https://pyodide.org), and
[libgme](https://github.com/libgme/game-music-emu) emulates the sound chip.

## Running it yourself

    python -m http.server

Then open http://localhost:8000. There's no build step. To run the tests, install [uv](https://docs.astral.sh/uv/) and
run `uv run pytest`.
