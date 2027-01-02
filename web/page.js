import { hidePlayer, showPlayer } from "./player.js";

const drop = document.getElementById("drop");
const input = document.getElementById("file");
const status = document.getElementById("status");
const working = document.getElementById("working");
const step = document.getElementById("step");
const bar = document.getElementById("bar");
const timeLeft = document.getElementById("left");
const preview = document.createElement("span");
const worker = new Worker("web/worker.js", { type: "module" });
let timer, began, work, ends; // of the converter's work: when it started, how much there was, and when it should be done
let made = []; // addresses of the files from the last song
let name = ""; // of the song that is being converted, without its extension

async function convert(file) {
  if (!file || input.disabled) return;
  hidePlayer();
  made.forEach(URL.revokeObjectURL);
  made = [];
  name = file.name.replace(/\.(vgm|vgz)$/i, "");
  setBusy(true);
  status.textContent = `Converting ${file.name}`;
  const data = await file.arrayBuffer();
  worker.postMessage({ data, name }, [data]);
}

function setBusy(busy) {
  input.disabled = busy;
  drop.classList.toggle("busy", busy);
  working.hidden = !busy;
  clearInterval(timer);
  if (!busy) return;
  work = undefined;
  bar.removeAttribute("value"); // it moves back and forth until the amount of work is known
  timeLeft.textContent = "";
  timer = setInterval(showTimeLeft, 1000);
}

function showStep(doing, left) {
  step.textContent = doing;
  if (left === undefined) return;
  const now = performance.now() / 1000;
  if (work === undefined) [began, work] = [now, left];
  // The finished part shows how fast this computer is.
  const pace = left < work ? (now - began) / (work - left) : 1;
  ends = now + left * pace;
  showTimeLeft();
}

function showTimeLeft() {
  if (work === undefined) return;
  const now = performance.now() / 1000;
  const seconds = Math.max(ends - now, 1);
  bar.value = Math.max(bar.value, (now - began) / (now - began + seconds));
  timeLeft.textContent = seconds > 90 ? `About ${Math.round(seconds / 60)} minutes left`
    : seconds > 10 ? `About ${Math.ceil(seconds / 10) * 10} seconds left` : "A few seconds left";
}

function address(content, type) {
  made.push(URL.createObjectURL(new Blob([content], { type })));
  return made.at(-1);
}

function button(text, act) {
  const made = document.createElement("button");
  made.textContent = text;
  made.onclick = act;
  return made;
}

function offer(zip, notes) {
  const file = document.createElement("a");
  file.href = address(zip, "application/zip");
  file.download = `${name}.zip`;
  const save = button("Download the song", () => file.click());
  preview.textContent = "";
  step.textContent = "Preparing the audio";
  const page = address(notes, "text/plain;charset=utf-8");
  const transcription = button("Raw transcription", () => open(page));
  transcription.title = "Every note as it was read from the Genesis song";
  status.replaceChildren(`${name} is done. `, save, " ", transcription, preview);
}

worker.onmessage = ({ data: { doing, left, zip, notes, error, previewError, tracks, rate } }) => {
  if (doing) {
    showStep(doing, left);
    return;
  }
  if (zip) {
    offer(zip, notes);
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
