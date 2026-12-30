// Runs the Python script with Pyodide, away from the page so that it doesn't freeze.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const MODULES = ["__init__", "genesis/__init__", ...["arrange", "brr", "channels", "chip", "convert", "drums", "folding",
  "instruments", "mml", "notes", "performance", "samples", "score", "vgm"].map((name) => `genesis/${name}`)];

async function loadGme() {
  const nothing = () => 8; // libgme never touches files
  const wasi = { fd_close: nothing, fd_seek: nothing, fd_write: nothing };
  const file = await (await fetch("gme/gme.wasm")).arrayBuffer();
  const { exports: gme } = (await WebAssembly.instantiate(file, { wasi_snapshot_preview1: wasi })).instance;
  gme._initialize();
  return {
    // Plays a VGM file and returns stereo samples
    render(vgm, rate, frames) {
      const from = gme.malloc(vgm.length), to = gme.malloc(frames * 4);
      new Uint8Array(gme.memory.buffer).set(vgm, from);
      const failed = gme.render(from, vgm.length, rate, frames * 2, to);
      const out = new Int16Array(gme.memory.buffer, to, frames * 2).slice();
      gme.free(from);
      gme.free(to);
      if (failed) throw new Error("libgme can't play this");
      return out;
    },
  };
}

async function load() {
  const [pyodide, gme] = await Promise.all([loadPyodide(), loadGme()]);
  await pyodide.loadPackage(["numpy", "scipy", "micropip"]);
  await pyodide.pyimport("micropip").install("pyloudnorm==0.2.0");
  pyodide.registerJsModule("gme", gme);
  pyodide.FS.mkdirTree("porting/genesis");
  await Promise.all(MODULES.map(async (name) => {
    const code = await (await fetch(`porting/${name}.py`)).text();
    pyodide.FS.writeFile(`porting/${name}.py`, code);
  }));
  return pyodide.pyimport("porting.genesis.convert");
}

const ready = load();

onmessage = async ({ data: { data, name } }) => {
  try {
    const script = await ready;
    const zip = script.convert(new Uint8Array(data), name).toJs();
    postMessage({ zip }, [zip.buffer]);
  } catch (error) {
    // A Python error's message ends with the line that says what's wrong
    postMessage({ error: String(error.message ?? error).trim().split("\n").pop().replace(/^ValueError: /, "") });
  }
};
