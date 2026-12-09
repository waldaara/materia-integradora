const $ = (id) => document.getElementById(id);
const fileInput = $("file");
const drop = $("drop");
const preview = $("preview");
const runButton = $("run");
const results = $("results");
const summary = $("summary");

const state = { file: null, view: "heatmap", family: "all", models: [], last: null, busy: false };

const VIEWS = { original: "Original", heatmap: "Mapa de calor", mask: "Máscara" };
const METRICS = [
  ["image_auroc", "I-AUROC"],
  ["f1", "F1"],
  ["pixel_ap", "P-AP"],
  ["au_pro", "AU-PRO"],
];

const escape = (text) =>
  String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const number = (value, digits = 3) =>
  value == null ? "—" : value.toLocaleString("es", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const score = (value) =>
  Math.abs(value) >= 1000 || (Math.abs(value) < 0.001 && value !== 0)
    ? value.toExponential(2).replace(".", ",")
    : value.toLocaleString("es", { maximumSignificantDigits: 4 });
const familyName = (supervised) => (supervised ? "Supervisado" : "No supervisado");

function el(tag, className, html) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (html != null) node.innerHTML = html;
  return node;
}

/* Pestañas */
document.querySelectorAll("[role=tab]").forEach((tab) =>
  tab.addEventListener("click", () => {
    document.querySelectorAll("[role=tab]").forEach((t) => t.setAttribute("aria-selected", t === tab));
    document.querySelectorAll(".tab-panel").forEach((p) => (p.hidden = p.id !== `tab-${tab.dataset.tab}`));
  }),
);

/* Controles segmentados */
document.querySelectorAll(".segmented").forEach((group) =>
  group.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    group.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === button));
    state[group.dataset.control] = button.dataset.value;
    render();
  }),
);

/* Selección de imagen */
function choose(file) {
  if (!file || !file.type.startsWith("image/")) return;
  state.file = file;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  $("hint").hidden = true;
  $("filename").textContent = `${file.name || "Imagen pegada"} · ${(file.size / 1024).toFixed(0)} KB`;
  runButton.disabled = state.busy;
}

fileInput.addEventListener("change", () => choose(fileInput.files[0]));
drop.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});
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
document.addEventListener("paste", (event) => {
  const item = [...event.clipboardData.items].find((i) => i.type.startsWith("image/"));
  if (item) choose(item.getAsFile());
});

/* Análisis */
runButton.addEventListener("click", analyze);

async function analyze() {
  if (!state.file || state.busy) return;
  state.busy = true;
  runButton.disabled = true;
  runButton.textContent = "Analizando…";
  $("empty").hidden = true;
  summary.hidden = true;
  results.replaceChildren(skeleton());
  const body = new FormData();
  body.append("file", state.file);
  const start = performance.now();
  try {
    const response = await fetch("/api/predict", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || response.statusText);
    state.last = { ...data, seconds: (performance.now() - start) / 1000 };
    render();
  } catch (error) {
    state.last = null;
    results.replaceChildren(el("div", "panel error-box", `<b>No se pudo analizar la imagen.</b> ${escape(error.message)}`));
  } finally {
    state.busy = false;
    runButton.disabled = false;
    runButton.textContent = "Analizar de nuevo";
  }
}

function skeleton() {
  const wrap = el("div", "grid");
  const count = state.models.length || 10;
  for (let i = 0; i < count; i += 1) wrap.append(el("div", "card skeleton", "<div></div><div></div><div></div>"));
  return wrap;
}

/* Resultados */
function visible(items) {
  if (state.family === "sup") return items.filter((r) => r.supervised);
  if (state.family === "unsup") return items.filter((r) => !r.supervised);
  return items;
}

function render() {
  if (!state.last) return;
  const items = state.last.results;
  renderSummary(items);
  const groups = [
    [true, "Supervisados", "Aprenden de tapas normales y de defectos reales con sus máscaras."],
    [false, "No supervisados", "Aprenden solo de tapas normales y marcan lo que se aleja de ellas."],
  ];
  const sections = groups
    .map(([supervised, title, text]) => {
      const members = visible(items).filter((r) => r.supervised === supervised);
      if (!members.length) return null;
      const flagged = members.filter((r) => r.defective).length;
      const section = el("section", "group");
      section.append(
        el("header", "group-head", `<h2>${title}</h2><span>${flagged} de ${members.length} la marcan defectuosa</span><p>${text}</p>`),
      );
      const grid = el("div", "grid");
      grid.append(...members.map(card));
      section.append(grid);
      return section;
    })
    .filter(Boolean);
  results.replaceChildren(...sections);
}

function renderSummary(items) {
  const ok = items.filter((r) => !r.error);
  const flagged = ok.filter((r) => r.defective);
  const share = ok.length ? flagged.length / ok.length : 0;
  const verdict = share > 0.5 ? "bad" : share === 0.5 ? "split" : "good";
  const title = { bad: "Probablemente defectuosa", good: "Probablemente normal", split: "Sin consenso" }[verdict];
  const family = (supervised) => {
    const members = ok.filter((r) => r.supervised === supervised);
    return `${members.filter((r) => r.defective).length}/${members.length}`;
  };
  const slowest = Math.max(0, ...ok.map((r) => r.ms));
  summary.className = `panel summary ${verdict}`;
  summary.innerHTML = `
    <div class="verdict">
      <span class="dot"></span>
      <div>
        <h2>${title}</h2>
        <p><b>${flagged.length} de ${ok.length}</b> modelos la marcan como defectuosa.
        Supervisados: ${family(true)} · No supervisados: ${family(false)}.</p>
      </div>
    </div>
    <div class="chart" aria-label="Margen de cada modelo respecto a su umbral">
      <div class="chart-head"><span>← Normal</span><span>umbral</span><span>Defectuosa →</span></div>
      ${ok
        .slice()
        .sort((a, b) => b.margin - a.margin)
        .map((r) => marginRow(r))
        .join("")}
    </div>
    <p class="meta">${escape(state.last.width)}×${escape(state.last.height)} px · respuesta en ${number(state.last.seconds, 1)} s · modelo más lento ${number(slowest, 0)} ms${
      items.length > ok.length ? ` · <span class="warn">${items.length - ok.length} con error</span>` : ""
    }</p>`;
  summary.hidden = false;
}

function marginRow(item) {
  // La barra se satura a ±3 órdenes de magnitud para que un valor extremo no aplaste al resto.
  const limit = 3;
  const value = Math.max(-limit, Math.min(limit, item.margin));
  const width = (Math.abs(value) / limit) * 50;
  const left = value >= 0 ? 50 : 50 - width;
  return `
    <div class="bar-row" title="${escape(item.label)}: puntuación ${score(item.score)}, umbral ${score(item.threshold)}">
      <span class="bar-label">${escape(item.label)}<i class="tag ${item.supervised ? "sup" : "unsup"}">${item.supervised ? "S" : "NS"}</i></span>
      <span class="bar-track"><span class="bar ${item.defective ? "bad" : "good"}" style="left:${left}%;width:${Math.max(width, 0.8)}%"></span></span>
    </div>`;
}

function card(item) {
  const node = el("article", `card ${item.error ? "failed" : item.defective ? "bad" : "good"}`);
  const head = `
    <header>
      <div>
        <h3>${escape(item.label)}</h3>
        <span class="tag ${item.supervised ? "sup" : "unsup"}">${familyName(item.supervised)}</span>
      </div>
      ${item.error ? "" : `<span class="badge">${item.defective ? "Defectuosa" : "Normal"}</span>`}
    </header>`;
  if (item.error) {
    node.innerHTML = `${head}<p class="error">${escape(item.error)}</p>`;
    return node;
  }
  const image = item[state.view];
  const metrics = item.metrics
    ? `<div class="chips">${METRICS.map(([key, name]) => `<span title="Media en TEST, 3 semillas"><b>${name}</b> ${number(item.metrics[key])}</span>`).join("")}</div>`
    : "";
  node.innerHTML = `
    ${head}
    <button class="shot" title="Ampliar">
      <img src="${image}" alt="${VIEWS[state.view]} de ${escape(item.label)}">
      <span class="shot-label">${VIEWS[state.view]}</span>
    </button>
    <dl>
      <dt>Puntuación</dt><dd>${score(item.score)}</dd>
      <dt>Umbral (VAL)</dt><dd>${score(item.threshold)}</dd>
      <dt>Área marcada</dt><dd>${!item.defective ? "—" : item.calibrated ? `${number(item.area, 1)} %` : `${number(item.area, 0)} % (fijo)`}</dd>
      <dt>Inferencia</dt><dd>${number(item.ms, 0)} ms</dd>
    </dl>
    ${metrics}
    <p class="desc">${escape(item.description)}</p>`;
  node.querySelector(".shot").addEventListener("click", () => zoom(item));
  return node;
}

/* Ampliación */
function zoom(item) {
  $("zoom-img").src = item[state.view];
  $("zoom-img").alt = `${VIEWS[state.view]} de ${item.label}`;
  $("zoom-caption").textContent = `${item.label} · ${VIEWS[state.view]} · ${item.defective ? "Defectuosa" : "Normal"} · semilla ${item.seed}, corrida ${item.run_id}`;
  $("zoom").showModal();
}
$("zoom").addEventListener("click", (event) => {
  if (event.target === $("zoom")) $("zoom").close();
});

/* Modelos */
function renderTable(models) {
  const best = Object.fromEntries(
    METRICS.map(([key]) => [key, Math.max(...models.map((m) => m.metrics?.[key] ?? -Infinity))]),
  );
  const rows = models
    .slice()
    .sort((a, b) => b.supervised - a.supervised || (b.metrics?.au_pro ?? 0) - (a.metrics?.au_pro ?? 0))
    .map(
      (m) => `
      <tr>
        <th scope="row">${escape(m.label)}<small>${escape(m.description)}</small></th>
        <td><span class="tag ${m.supervised ? "sup" : "unsup"}">${familyName(m.supervised)}</span></td>
        ${METRICS.map(([key]) => {
          const value = m.metrics?.[key];
          return `<td class="num ${value != null && Math.abs(value - best[key]) < 5e-4 ? "best" : ""}">${number(value)}</td>`;
        }).join("")}
        <td class="num">${m.crop ? `${m.resize} → ${m.crop}` : m.resize} px</td>
        <td><span class="${m.ready ? "ok" : "warn"}" title="${escape(m.error || m.run_id)}">${m.ready ? "Listo" : "Sin cargar"}</span></td>
      </tr>`,
    )
    .join("");
  $("models-table").innerHTML = `
    <thead><tr><th>Modelo</th><th>Tipo</th>${METRICS.map(([, name]) => `<th class="num">${name}</th>`).join("")}<th class="num">Entrada</th><th>Estado</th></tr></thead>
    <tbody>${rows}</tbody>`;
}

async function loadModels() {
  const health = $("health");
  try {
    const response = await fetch("/api/models");
    const info = await response.json();
    state.models = info.models;
    const ready = info.models.filter((m) => m.ready).length;
    health.textContent = `${ready}/${info.models.length} modelos listos · ${info.device.toUpperCase()}`;
    health.className = `pill ${ready === info.models.length ? "ok" : "warn"}`;
    const missing = info.models.filter((m) => !m.ready);
    if (missing.length) health.title = missing.map((m) => `${m.label}: ${m.error}`).join("\n");
    document.querySelector('[data-fill="pixel_probability"]').textContent = number(info.pixel_probability, 1);
    document.querySelector('[data-fill="mask_fraction"]').textContent = `${number(100 * info.mask_fraction, 0)} %`;
    renderTable(info.models);
  } catch {
    health.textContent = "API no disponible";
    health.className = "pill warn";
  }
}

loadModels();
