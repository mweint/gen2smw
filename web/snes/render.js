// Entry point for build.sh. Solar's driver includes a four-byte upload header.
import { compiler } from "@amk/compiler";
import { emptySample, parseBrr } from "@amk/spc/brr";
import { UPLOAD_HEADER_BYTES } from "@amk/spc/driver";
import { buildSpc } from "@amk/spc/export";
import { computeSpcLayout } from "@amk/spc/layout";
import { instantiate } from "@amk/spc/wasm-host";
import layout from "driver/manifest.json";
import program from "driver/main.bin";
import spcBase from "driver/SPCBase.bin";
import dspBase from "driver/SPCDSPBase.bin";

// Solar needs a nonempty message for validation. We report codes and line numbers.
globalThis.$localize = ([key]) => key;

// Both reference SPCs put the local song at $2A54. Match that address for
// identical pointers and playback timing, keeping Solar's own song slot.
const manifest = { ...layout, localPos: 0x2a54 };
const programData = program.subarray(UPLOAD_HEADER_BYTES);
const pointer = manifest.songPointers - manifest.programPos + 2 * (manifest.songIndex - 1);
new DataView(programData.buffer, programData.byteOffset).setUint16(pointer, manifest.localPos, true);
const driver = { manifest, spcBase, dspBase, programData };
const tooBig = "The song and samples are too big for SNES sound memory.";

export function makeSpc(source, files) {
  const result = compiler.compile({
    source, aramAddress: manifest.localPos,
    options: { sampleNames: [...files.keys()], sampleGroups: manifest.sampleGroups },
  });
  if (!result.ok) {
    const { code, span } = result.diagnostics.find(d => d.severity === "error");
    if (code === "AMK0300") throw new Error(tooBig);
    if (code === "AMK0058") throw new Error(`A sample on line ${span.line} is missing.`);
    throw new Error(`AddmusicK couldn't compile line ${span.line} (${code}).`);
  }

  // Keep #optimized's sample numbers, but our songs only play their own BRRs.
  const { data, stats } = result;
  const samples = stats.sampleNames.map((name, i) => {
    if (stats.sampleGroups[i]) return emptySample(name);
    try {
      return parseBrr(name, files.get(name));
    } catch {
      throw new Error(`The sample ${name} isn't valid BRR.`);
    }
  });
  const { echoBufferSize } = stats;
  if (computeSpcLayout(driver, samples, data.length, echoBufferSize).freeBytes < 0) {
    throw new Error(tooBig);
  }
  return buildSpc({ driver, songData: data, samples, echoBufferSize }).spc;
}

// Plays so many stereo samples of a song file. `files` are its BRR samples by name.
export async function renderPort(source, files, frames) {
  const spc = makeSpc(source, files);
  const file = await fetch(new URL("chip.wasm", import.meta.url));
  if (!file.ok) throw new Error("The SNES sound chip couldn't load.");
  const core = instantiate(await WebAssembly.compile(await file.arrayBuffer()));
  core.loadSpc(spc);
  return core.renderView(frames);
}
