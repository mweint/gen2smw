const drop = document.getElementById("drop");
const input = document.getElementById("file");
const status = document.getElementById("status");
const worker = new Worker("web/worker.js", { type: "module" });
let name = ""; // of the song that is being converted, without its extension

async function convert(file) {
  if (!file || input.disabled) return;
  name = file.name.replace(/\.(vgm|vgz)$/i, "");
  setBusy(true);
  status.textContent = `Converting ${file.name}. This can take a minute or two.`;
  const data = await file.arrayBuffer();
  worker.postMessage({ data, name }, [data]);
}

function setBusy(busy) {
  input.disabled = busy;
  drop.classList.toggle("busy", busy);
}

function download(zip) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([zip], { type: "application/zip" }));
  link.download = link.textContent = `${name}.zip`;
  status.replaceChildren("Done: ", link);
  link.click();
}

worker.onmessage = ({ data: { zip, error } }) => {
  setBusy(false);
  input.value = ""; // so that the same file can be picked again
  if (error) {
    status.textContent = `That didn't work: ${error}`;
  } else {
    download(zip);
  }
};
worker.onerror = () => {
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
