// Loads libgme, which plays VGM files on emulated Genesis chips.

const VOICES = 10; // that voices.cpp writes

// The system calls that a WASI program expects. libgme never touches files, so they all fail.
const BAD_FILE = 8;
const wasi = { fd_close: () => BAD_FILE, fd_seek: () => BAD_FILE, fd_write: () => BAD_FILE };

export async function loadGme() {
  const file = await fetch(new URL("gme.wasm", import.meta.url));
  const { instance } = await WebAssembly.instantiate(await file.arrayBuffer(), { wasi_snapshot_preview1: wasi });
  instance.exports._initialize();
  const gme = instance.exports;
  return {
    // Plays the bytes of a VGM file and returns 16-bit stereo samples
    render: (vgm, rate, frames) => play(gme, vgm, frames * 4, (input, output) => gme.render(input, vgm.length, rate, frames * 2, output),
      (output) => new Int16Array(gme.memory.buffer, output, frames * 2).slice()),
    // Plays them once and returns the mono samples of each of these voices: 0 to 5 are the FM chip's, 6 to 9 the others
    voices: (vgm, rate, frames, numbers) => play(gme, vgm, frames * 2 * VOICES, (input, output) => gme.voices(input, rate, frames, output),
      (output) => [...numbers].map((number) => new Int16Array(gme.memory.buffer, output + number * frames * 2, frames).slice())),
  };
}

function play(gme, vgm, size, start, read) {
  const input = gme.malloc(vgm.length);
  const output = gme.malloc(size);
  new Uint8Array(gme.memory.buffer).set(vgm, input);
  const failed = start(input, output);
  const samples = failed || read(output);
  gme.free(input);
  gme.free(output);
  if (failed) throw new Error("libgme can't play this");
  return samples;
}
