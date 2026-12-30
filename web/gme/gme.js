// Loads libgme, which plays VGM files on emulated Genesis chips.

// The system calls that a WASI program expects. libgme never touches files, so they all fail.
const BAD_FILE = 8;
const wasi = { fd_close: () => BAD_FILE, fd_seek: () => BAD_FILE, fd_write: () => BAD_FILE };

export async function loadGme() {
  const file = await fetch(new URL("gme.wasm", import.meta.url));
  const { instance } = await WebAssembly.instantiate(await file.arrayBuffer(), { wasi_snapshot_preview1: wasi });
  instance.exports._initialize();
  return { render: (vgm, rate, frames) => render(instance.exports, vgm, rate, frames) };
}

// Plays the bytes of a VGM file and returns 16-bit stereo samples
function render(gme, vgm, rate, frames) {
  const input = gme.malloc(vgm.length);
  const output = gme.malloc(frames * 4);
  new Uint8Array(gme.memory.buffer).set(vgm, input);
  const failed = gme.render(input, vgm.length, rate, frames * 2, output);
  const samples = new Int16Array(gme.memory.buffer, output, frames * 2).slice();
  gme.free(input);
  gme.free(output);
  if (failed) throw new Error("libgme can't play this");
  return samples;
}
