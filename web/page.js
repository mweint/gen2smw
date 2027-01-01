import { clock, hidePlayer, showPlayer } from "./player.js";

const drop = document.getElementById("drop");
const input = document.getElementById("file");
const status = document.getElementById("status");
const working = document.getElementById("working");
const step = document.getElementById("step");
const elapsed = document.getElementById("elapsed");
const preview = document.createElement("span");
const worker = new Worker("web/worker.js", { type: "module" });
let timer; // shows how long the converter has been at it
let name = ""; // of the song that is being converted, without its extension

async function convert(file) {
  if (!file || input.disabled) return;
  hidePlayer();
  const previous = status.querySelector("a");
  if (previous) URL.revokeObjectURL(previous.href);
  name = file.name.replace(/\.(vgm|vgz)$/i, "");
  setBusy(true);
  status.textContent = `Converting ${file.name}. A long song can take several minutes.`;
  const data = await file.arrayBuffer();
  worker.postMessage({ data, name }, [data]);
}

function setBusy(busy) {
  input.disabled = busy;
  drop.classList.toggle("busy", busy);
  working.hidden = !busy;
  clearInterval(timer);
  if (!busy) return;
  const started = performance.now();
  const show = () => elapsed.textContent = clock((performance.now() - started) / 1000);
  show();
  timer = setInterval(show, 1000);
}

function download(zip) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([zip], { type: "application/zip" }));
  link.download = link.textContent = `${name}.zip`;
  preview.textContent = "";
  step.textContent = "Preparing the audio";
  status.replaceChildren("Done: ", link, preview);
  link.click();
}

worker.onmessage = ({ data: { doing, zip, error, previewError, tracks, rate } }) => {
  if (doing) {
    step.textContent = doing;
    return;
  }
  if (zip) {
    download(zip);
    return;
  }
  setBusy(false);
  input.value = ""; // so that the same file can be picked again
  if (error) {
    status.textContent = `That didn't work: ${error}`;
  } else {
    preview.textContent = previewError ? ` Can't play the SNES port: ${previewError}` : "";
    try {
      if (tracks) showPlayer(tracks, rate);
    } catch {
      preview.textContent = " This browser couldn't load the audio for playback.";
    }
  }
};
worker.onerror = () => {
  working.hidden = true;
  if (preview.isConnected) {
    preview.textContent = " Can't play the SNES port because the audio worker stopped.";
    return;
  }
  status.textContent = "The converter didn't load. Check your connection and reload the page.";
};

input.onchange = () => convert(input.files[0]);
document.ondragover = (event) => {
  event.preventDefault();
  drop.classList.add("over");
};
document.ondragleave = () => drop.classList.remove("over");
document.ondrop = (event) => {
  event.preventDefault();
  drop.classList.remove("over");
  convert(event.dataTransfer.files[0]);
};
