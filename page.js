const drop = document.getElementById("drop");
const input = document.getElementById("file");
const status = document.getElementById("status");
const worker = new Worker("worker.js", { type: "module" });
let name = "";

function start(file) {
  if (!file || input.disabled) return;
  name = file.name.replace(/\.(vgm|vgz)$/i, "");
  busy(true);
  status.textContent = `Converting ${file.name}. This can take a minute or two.`;
  file.arrayBuffer().then((data) => worker.postMessage({ data, name }, [data]));
}

function busy(yes) {
  input.disabled = yes;
  drop.classList.toggle("busy", yes);
}

worker.onmessage = ({ data: { zip, error } }) => {
  busy(false);
  input.value = "";
  if (error) {
    status.textContent = `That didn't work: ${error}`;
    return;
  }
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([zip], { type: "application/zip" }));
  link.download = link.textContent = `${name}.zip`;
  status.replaceChildren("Done: ", link);
  link.click();
};
worker.onerror = () => {
  status.textContent = "The converter didn't load. Check your connection and reload the page.";
};

input.onchange = () => start(input.files[0]);
document.ondragover = (event) => {
  event.preventDefault();
  drop.classList.add("over");
};
document.ondragleave = () => drop.classList.remove("over");
document.ondrop = (event) => {
  event.preventDefault();
  drop.classList.remove("over");
  start(event.dataTransfer.files[0]);
};
