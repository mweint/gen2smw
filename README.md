# gen2smw

Drop in a Genesis song, get back a song for Super Mario World: https://mweint.github.io/gen2smw/

You give it a `.vgm` or `.vgz` file. You get a zip with an AddmusicK `.txt` and a folder of `.brr` samples. The `.txt`
goes in AddmusicK's `music` folder and the samples folder goes in `samples`.

It reads the notes straight out of the file. For the samples, it plays each Genesis instrument on an emulated sound
chip and records it. Everything runs in your browser, so your song isn't uploaded anywhere.

It can't do these yet, and it'll tell you if your song is one of them:

- songs that use the square-wave chip (only FM and drum samples work, which rules out a lot of games)
- songs with an intro, or that don't loop
- PAL songs
- songs that play drum samples at different speeds

I've only tried it on ToeJam & Earl so far, so expect some surprises with other games.

To run it on your own computer, run `python -m http.server` in this folder and open http://localhost:8000. The Python
part runs on [Pyodide](https://pyodide.org), and the sound chip is
[libgme](https://github.com/libgme/game-music-emu) (LGPL, see `gme/license.txt`).
