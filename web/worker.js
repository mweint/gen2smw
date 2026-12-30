// Runs the converter, which is Python, away from the page so that the page doesn't freeze.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";
import { loadGme } from "./gme/gme.js";

async function loadConverter() {
  const [pyodide, gme, modules] = await Promise.all([loadPyodide(), loadGme(), loadModuleList()]);
  await pyodide.loadPackage(["numpy", "scipy", "micropip"]);
  await pyodide.pyimport("micropip").install("pyloudnorm==0.2.0");
  pyodide.registerJsModule("gme", gme);
  await Promise.all(Object.entries(modules).map(([folder, names]) => copyFolder(pyodide, folder, names)));
  return pyodide.pyimport("gen2smw.convert");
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

// A Python error ends with the line that says what's wrong
function reason(error) {
  return String(error.message ?? error).trim().split("\n").pop().replace(/^ValueError: /, "");
}

const converter = loadConverter();

onmessage = async ({ data: { data, name } }) => {
  try {
    const { convert } = await converter;
    const zip = convert(new Uint8Array(data), name).toJs();
    postMessage({ zip }, [zip.buffer]);
  } catch (error) {
    postMessage({ error: reason(error) });
  }
};
