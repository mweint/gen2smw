// Runs the converter, which is Python, away from the page so that the page doesn't freeze.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";
import { loadGme } from "./gme/gme.js";

async function loadConverter() {
  const [pyodide, gme, modules] = await Promise.all([loadPyodide(), loadGme(), loadModuleList()]);
  await pyodide.loadPackage(["numpy", "scipy"]);
  pyodide.registerJsModule("gme", gme);
  await Promise.all(Object.entries(modules).map(([folder, names]) => copyFolder(pyodide, folder, names)));
  showProgress(pyodide);
  return { pyodide, gme, convert: pyodide.pyimport("gen2smw.convert").convert };
}

// Every file of the converter, by folder. Each folder also has an __init__.py.
async function loadModuleList() {
  const file = await fetch(new URL("modules.json", import.meta.url));
  return file.json();
}

async function copyFolder(pyodide, folder, names) {
  pyodide.FS.mkdirTree(`gen2smw/${folder}`);
  await Promise.all(["__init__", ...names].map(async (name) => {
    const path = `gen2smw/${folder}/${name}.py`;
    const file = await fetch(new URL(`../${path}`, import.meta.url));
    pyodide.FS.writeFile(path, await file.text());
  }));
}

// The converter logs what it's doing. Pass that on to the page.
function showProgress(pyodide) {
  const listen = pyodide.runPython(`
import logging

def listen(show):
    handler = logging.Handler()
    handler.emit = lambda record: show(record.getMessage(), record.left)
    logger = logging.getLogger("gen2smw.progress")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
listen`);
  listen((doing, left) => postMessage({ doing, left }));
  listen.destroy();
}

// A Python error ends with the line that says what's wrong
function reason(error) {
  return String(error.message ?? error).trim().split("\n").pop().replace(/^ValueError: /, "");
}

const converter = loadConverter();
const RATE = 32000; // samples per second, as the SNES plays them
const LONGEST = 300; // seconds to play

function takeResult(result) {
  try {
    return result.toJs();
  } finally {
    result.destroy();
  }
}

// Read the finished download, independent of the converter's intermediate files.
function unpack(pyodide, zip, data) {
  const read = pyodide.runPython(`
from gzip import decompress
from io import BytesIO
from zipfile import ZipFile

def read_song(zip_data, original):
    vgm = bytes(original.to_py())
    if vgm.startswith(b"\\x1f\\x8b"):
        vgm = decompress(vgm)
    with ZipFile(BytesIO(zip_data.to_py())) as archive:
        song = next(path for path in archive.namelist() if path.endswith(".txt"))
        samples = [(path.split("/")[-1], archive.read(path))
                   for path in archive.namelist() if path.endswith(".brr")]
        return archive.read(song).decode("utf-8-sig"), samples, vgm
read_song`);
  try {
    return takeResult(read(zip, data));
  } finally {
    read.destroy();
  }
}

// Web Audio takes one floating-point array per channel.
function stereo(samples) {
  const left = new Float32Array(samples.length / 2);
  const right = new Float32Array(left.length);
  for (let i = 0; i < left.length; i++) {
    left[i] = samples[2 * i] / 32768;
    right[i] = samples[2 * i + 1] / 32768;
  }
  return [left, right];
}

onmessage = async ({ data: { data, name } }) => {
  const original = new Uint8Array(data);
  let zip, notes;
  try {
    postMessage({ doing: "Loading the converter" });
    const { convert } = await converter;
    [zip, notes] = takeResult(convert(original, name));
    postMessage({ zip, notes });
  } catch (error) {
    postMessage({ error: reason(error) });
    return;
  }

  try {
    const { pyodide, gme } = await converter;
    const [source, files, vgm] = unpack(pyodide, zip, original);
    // VGM counts one pass in 44,100 Hz samples, even when played at another rate.
    const seconds = new DataView(vgm.buffer, vgm.byteOffset).getUint32(0x18, true) / 44100;
    const frames = Math.ceil(Math.min(LONGEST, seconds) * RATE);
    const tracks = [stereo(gme.render(vgm, RATE, frames))];
    let previewError;
    try {
      const { renderPort } = await import("./snes/snes.js");
      tracks.push(stereo(await renderPort(source, new Map(files), frames)));
    } catch (error) {
      previewError = reason(error); // the original can still be played
    }
    postMessage({ tracks, rate: RATE, previewError }, tracks.flat().map(channel => channel.buffer));
  } catch (error) {
    postMessage({ previewError: reason(error) });
  }
};
