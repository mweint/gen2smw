# gen2smw

Turn a Sega Genesis song into a song for Super Mario World.

**Use it here: https://mweint.github.io/gen2smw/**

1. Drop in a `.vgm` or `.vgz` file.
2. Wait a minute or two. You get a zip with an AddmusicK song (`.txt`) and a folder of samples (`.brr`).
3. Put the `.txt` in AddmusicK's `music` folder and the samples folder in `samples`.

Everything runs in your browser. Your song isn't uploaded anywhere.

## What it can't do

It'll tell you if it can't do your song. The usual reasons:

- It uses the square-wave chip. Only FM and drum samples work, which rules out a lot of games.
- It has notes that only play on the left or right.
- It has an intro, or it doesn't loop.
- It isn't in 4/4 or 6/4.
- It plays its drum samples at different speeds.
- It's from a PAL console.
- It's too big for the SNES's sound memory.

A few rarer tricks of the FM chip don't work either.

I've only tried it on ToeJam & Earl so far, so expect some surprises with other games.

## How the code is laid out

`gen2smw/` is the converter, in Python. `convert.py` runs its steps, and each step has a folder:

| Step | Folder | What it does |
| --- | --- | --- |
| 1 | `reading/` | Finds the notes and drum hits in the file |
| 2 | `instruments/` | Records each Genesis instrument and makes a SNES sample of it |
| 3 | `score/` | Gives every part a SNES channel and puts its notes on the beat |
| 4 | `loops/` | Finds what the song repeats, so that it's written once |
| 5 | `song_file/` | Writes the AddmusicK text |

`emulator.py` plays the song and its instruments, so that the converter can hear what they sound like.

`index.html` and `web/` are the page. It runs the converter with [Pyodide](https://pyodide.org), and
[libgme](https://github.com/libgme/game-music-emu) emulates the sound chip.

## Running it yourself

    python -m http.server

Then open http://localhost:8000. There's no build step. To run the tests, install [uv](https://docs.astral.sh/uv/) and
run `uv run pytest`.
