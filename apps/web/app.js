const fileInput = document.getElementById("file");
const drop = document.getElementById("drop");
const preview = document.getElementById("preview");
const hint = document.getElementById("hint");
const runButton = document.getElementById("run");
const statusLine = document.getElementById("status");
const results = document.getElementById("results");
let selected = null;
let view = "heatmap";
let last = [];

const format = (value) =>
  Math.abs(value) >= 100 || Math.abs(value) < 0.01 ? value.toExponential(3) : value.toFixed(4);

function choose(file) {
  if (!file || !file.type.startsWith("image/")) return;
  selected = file;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  hint.hidden = true;
  runButton.disabled = false;
}

function card(item) {
  const div = document.createElement("article");
  div.className = "card";
  if (item.error) {
    div.innerHTML = `<h2>${item.label}</h2><p class="error">${item.error}</p>`;
    return div;
  }
  const verdict = item.defective ? "Defectuosa" : "Normal";
  div.innerHTML = `
    <h2>${item.label} <span class="badge ${item.defective ? "bad" : "good"}">${verdict}</span></h2>
    <img src="${item[view]}" alt="${view === "heatmap" ? "Mapa de calor" : "Máscara"} de ${item.label}">
    <dl>
      <dt>Puntuación</dt><dd>${format(item.score)}</dd>
      <dt>Umbral</dt><dd>${format(item.threshold)}</dd>
      <dt>Área sobre umbral</dt><dd>${(100 * item.mask_ratio).toFixed(1)} %</dd>
      <dt>Inferencia</dt><dd>${item.ms} ms</dd>
      <dt>Corrida</dt><dd title="${item.run_id}">semilla ${item.seed}</dd>
    </dl>`;
  return div;
}

function render() {
  results.replaceChildren(...last.map(card));
}

async function loadModels() {
  const response = await fetch("/api/models");
  const info = await response.json();
  const missing = info.models.filter((m) => !m.ready);
  statusLine.textContent =
    `Dispositivo: ${info.device}. ` +
    (missing.length
      ? `Sin cargar: ${missing.map((m) => m.label).join(", ")}.`
      : "Los cuatro modelos están listos.");
}

fileInput.addEventListener("change", () => choose(fileInput.files[0]));
drop.addEventListener("dragover", (event) => {
  event.preventDefault();
  drop.classList.add("over");
});
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("over");
  choose(event.dataTransfer.files[0]);
});

runButton.addEventListener("click", async () => {
  runButton.disabled = true;
  statusLine.textContent = "Analizando…";
  const body = new FormData();
  body.append("file", selected);
  try {
    const response = await fetch("/api/predict", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || response.statusText);
    last = data.results;
    render();
    const flagged = last.filter((r) => r.defective).length;
    statusLine.textContent = `${flagged} de ${last.length} modelos la marcan como defectuosa.`;
  } catch (error) {
    statusLine.textContent = `Error: ${error.message}`;
  } finally {
    runButton.disabled = false;
  }
});

document.querySelectorAll(".toggle button").forEach((button) =>
  button.addEventListener("click", () => {
    view = button.dataset.view;
    document.querySelectorAll(".toggle button").forEach((b) => b.classList.toggle("active", b === button));
    render();
  }),
);

loadModels().catch(() => (statusLine.textContent = "No se pudo contactar con la API."));
