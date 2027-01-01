/* Demo de detección de anomalías en tapas: inspección, resultados y análisis. */

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const SVG = "http://www.w3.org/2000/svg";

const state = {
  models: [],
  byName: {},
  defaults: { pixel_probability: 0.5, mask_fraction: 0.02 },
  study: null,
  file: null,
  busy: false,
  result: null,
  layer: "heat",
  opacity: 0.7,
  prob: 0.5,
  frac: 0.02,
  family: "all",
  set: "all",
  order: "family",
  scatterY: "au_pro",
  metric: "au_pro",
  spread: "none",
  sort: { key: null, dir: -1 },
  overlapMetric: "dice",
  pairedMetric: "specificity",
  trainingMetric: "au_pro",
  scarcityMetric: "image_auroc",
  deltaMetric: "au_pro",
  viewer: null,
};

/* ---------- Formato ---------- */

const fmt = (value, digits = 3) =>
  value == null || Number.isNaN(value)
    ? "—"
    : value.toLocaleString("es", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const pct = (value, digits = 1) => (value == null ? "—" : `${fmt(100 * value, digits)} %`);
const sci = (value) =>
  Math.abs(value) >= 1000 || (Math.abs(value) < 0.001 && value !== 0)
    ? value.toExponential(2).replace(".", ",")
    : value.toLocaleString("es", { maximumSignificantDigits: value < 1 && value > 0.999 ? 7 : 4 });
const signed = (value, digits = 2) => `${value > 0 ? "+" : value < 0 ? "−" : "±"}${fmt(Math.abs(value), digits)}`;
const esc = (text) =>
  String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const label = (name) => state.byName[name]?.label ?? name;
const isSup = (name) => !!state.byName[name]?.supervised;
const family = (name) => (isSup(name) ? "Supervisado" : "No supervisado");
/* Las variantes de E9 comparten arquitectura con una línea base, pero se eligieron después de ver TEST. */
const isVar = (name) => !!state.byName[name]?.variant;
const baseOf = (name) => state.byName[name]?.base ?? name;
const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
const sd = (values) => {
  if (values.length < 2) return 0;
  const m = mean(values);
  return Math.sqrt(values.reduce((a, b) => a + (b - m) ** 2, 0) / (values.length - 1));
};

/* Métricas con su nombre, si más alto es mejor y cuántos decimales mostrar. */
const METRICS = {
  image_auroc: { name: "I-AUROC", up: true, d: 3, group: "Imagen" },
  image_ap: { name: "I-AP", up: true, d: 3, group: "Imagen" },
  f1: { name: "F1", up: true, d: 3, group: "Imagen" },
  precision: { name: "Precisión", up: true, d: 3, group: "Imagen" },
  recall: { name: "Exhaustividad", short: "Exhaust.", up: true, d: 3, group: "Imagen" },
  specificity: { name: "Especificidad", short: "Especif.", up: true, d: 3, group: "Imagen" },
  pixel_auroc: { name: "P-AUROC", up: true, d: 3, group: "Píxel" },
  pixel_ap: { name: "P-AP", up: true, d: 3, group: "Píxel" },
  au_pro: { name: "AU-PRO", up: true, d: 3, group: "Píxel" },
  dice: { name: "Dice", up: true, d: 3, group: "Píxel" },
  latency_p50_ms: { name: "Latencia p50", up: false, d: 1, unit: "ms", group: "Costo" },
  latency_p95_ms: { name: "Latencia p95", up: false, d: 1, unit: "ms", group: "Costo" },
  images_per_second: { name: "Imágenes/s", up: true, d: 1, group: "Costo" },
  fit_minutes: { name: "Entrenamiento", up: false, d: 1, unit: "min", group: "Costo" },
  peak_reserved_gib: { name: "Memoria (ajuste)", short: "Mem. ajuste", up: false, d: 2, unit: "GiB", group: "Costo" },
  inference_peak_gib: { name: "Memoria (inferencia)", short: "Mem. inferencia", up: false, d: 2, unit: "GiB", group: "Costo" },
};

/* ---------- Navegación ---------- */

function route() {
  const page = (location.hash.slice(1) || "inspeccion").split("/")[0];
  const known = $$(".page").some((p) => p.dataset.page === page) ? page : "inspeccion";
  $$(".page").forEach((p) => (p.hidden = p.dataset.page !== known));
  $$(".nav a").forEach((a) => a.setAttribute("aria-current", a.dataset.route === known ? "page" : "false"));
  window.scrollTo({ top: 0 });
  if (state.summary) drawCharts();
}

/* Las gráficas se dibujan al ancho de su contenedor, así que solo las de la página visible. */
function drawCharts() {
  const visible = (id) => $(id).offsetParent !== null;
  if (visible("#scatter")) drawScatter();
  if (visible("#dots")) drawDots();
  if (visible("#overlap")) drawOverlap();
  if (visible("#forest")) drawForest();
  if (visible("#training")) drawTraining();
  if (visible("#scarcity")) drawScarcity();
  if (visible("#deltas")) drawDeltas();
}
window.addEventListener("hashchange", route);
const bar = $(".bar");
const onScroll = () => bar.classList.toggle("scrolled", window.scrollY > 4);
window.addEventListener("scroll", onScroll, { passive: true });
onScroll();

/* Controles segmentados: cada grupo escribe su valor en state y vuelve a dibujar. */
$$(".seg[data-control]").forEach((group) => {
  group.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    $$("button", group).forEach((b) => {
      b.classList.toggle("on", b === button);
      b.setAttribute("aria-checked", b === button);
    });
    state[group.dataset.control] = button.dataset.value;
    refresh(group.dataset.control);
  });
});

function refresh(control) {
  if (["layer", "family", "order", "set"].includes(control)) {
    syncLayerControls();
    if (state.result) renderCards();
    else placeholders();
    if (state.viewer) renderViewer();
  }
  if (control === "trainingMetric") drawTraining();
  if (control === "scarcityMetric") drawScarcity();
  if (control === "deltaMetric") drawDeltas();
  if (control === "scatterY") drawScatter();
  if (control === "spread") drawResultsTable();
  if (control === "overlapMetric") drawOverlap();
  if (control === "pairedMetric") drawForest();
}

function syncLayerControls() {
  $$("[data-show]").forEach((el) => (el.hidden = el.dataset.show !== state.layer));
}

/* ---------- Tooltip ---------- */

const tip = $("#tooltip");
function showTip(event, html) {
  tip.innerHTML = html;
  tip.hidden = false;
  const box = tip.getBoundingClientRect();
  const x = Math.min(event.clientX + 14, window.innerWidth - box.width - 8);
  const y = event.clientY + 16 + box.height > window.innerHeight ? event.clientY - box.height - 12 : event.clientY + 16;
  tip.style.transform = `translate(${x}px, ${y}px)`;
}
const hideTip = () => (tip.hidden = true);

/* ---------- Carga de imagen ---------- */

const fileInput = $("#file");
const drop = $("#drop");

function choose(file) {
  if (!file || !file.type.startsWith("image/")) return;
  state.file = file;
  $("#preview").src = URL.createObjectURL(file);
  $("#preview").hidden = false;
  $("#hint").hidden = true;
  $("#file-meta").hidden = false;
  $("#file-name").textContent = `${file.name || "Imagen pegada"} · ${Math.round(file.size / 1024)} KB`;
  $("#run").disabled = state.busy;
  $("#run-label").textContent = "Analizar";
}

function clearFile() {
  state.file = null;
  fileInput.value = "";
  $("#preview").hidden = true;
  $("#hint").hidden = false;
  $("#file-meta").hidden = true;
  $("#run").disabled = true;
}

fileInput.addEventListener("change", () => choose(fileInput.files[0]));
$("#clear").addEventListener("click", (event) => {
  event.preventDefault();
  clearFile();
});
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
  const item = [...(event.clipboardData?.items ?? [])].find((i) => i.type.startsWith("image/"));
  if (item) choose(item.getAsFile());
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.target.closest("input, select, button, dialog") && state.file) analyze();
});
$("#run").addEventListener("click", analyze);

/* Controles deslizantes de la capa */
function bindRange(id, key, scale, show) {
  const input = $(`#${id}`);
  const out = $(`#${id}-out`);
  const update = () => {
    state[key] = input.value / scale;
    out.textContent = show(state[key]);
    redrawLayers();
  };
  input.addEventListener("input", update);
  return (value) => {
    input.value = Math.round(value * scale);
    out.textContent = show(value);
  };
}
bindRange("opacity", "opacity", 100, (v) => `${Math.round(v * 100)} %`);
const setProb = bindRange("prob", "prob", 100, (v) => fmt(v, 2));
const setFrac = bindRange("frac", "frac", 1000, (v) => `${fmt(100 * v, 1)} %`);

/* ---------- Análisis de una imagen ---------- */

async function analyze() {
  if (!state.file || state.busy) return;
  state.busy = true;
  $("#run").disabled = true;
  $("#run-label").textContent = "Analizando…";
  $("#run").classList.add("loading");
  $("#empty").hidden = true;
  $("#verdict").hidden = true;
  $("#cards").replaceChildren(skeleton());
  const body = new FormData();
  body.append("file", state.file);
  const start = performance.now();
  try {
    const response = await fetch("/api/predict", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || response.statusText);
    // Cada vista se decodifica una sola vez y la comparten los modelos con el mismo preprocesamiento.
    const views = Object.fromEntries(
      await Promise.all(Object.entries(data.views ?? {}).map(async ([key, src]) => [key, await loadImage(src)])),
    );
    const results = await Promise.all(data.results.map((item) => decode(item, views)));
    state.result = { ...data, results, seconds: (performance.now() - start) / 1000 };
    renderVerdict();
    renderCards();
  } catch (error) {
    state.result = null;
    const box = document.createElement("div");
    box.className = "panel alert";
    box.innerHTML = `<b>No se pudo analizar la imagen.</b><span>${esc(error.message)}</span>`;
    $("#cards").replaceChildren(box);
  } finally {
    state.busy = false;
    $("#run").disabled = !state.file;
    $("#run").classList.remove("loading");
    $("#run-label").textContent = "Analizar de nuevo";
  }
}

function skeleton() {
  const grid = document.createElement("div");
  grid.className = "cards";
  for (let i = 0; i < (state.models.length || 10); i += 1) {
    const card = document.createElement("div");
    card.className = "card skeleton";
    card.innerHTML = "<i></i><i></i><i></i>";
    grid.append(card);
  }
  return grid;
}

/* Antes de analizar: una tarjeta vacía por modelo, para que se vea qué va a pasar. */
function placeholders() {
  if (state.result) return;
  const items = inspectorOrder(state.models.map((m) => ({ ...m, metrics: { au_pro: summaryOf(m.name).au_pro?.mean ?? m.metrics?.au_pro } })));
  $("#cards").replaceChildren(grouped(items, (m) => {
    const card = document.createElement("article");
    card.className = `card ghost ${m.variant ? "variant" : ""}`;
    card.innerHTML = `
      <header><div><h3>${esc(m.label)}${m.variant ? `<span class="e9">E9</span>` : ""}</h3><span class="fam-label">${family(m.name)}</span></div>
        <span class="pill">${m.ready ? "En espera" : "No cargado"}</span></header>
      <div class="frame"><svg viewBox="0 0 100 100" aria-hidden="true"><circle cx="50" cy="50" r="30"/><circle cx="50" cy="50" r="20"/><circle cx="50" cy="50" r="10"/></svg></div>
      <div class="card-foot"><span>AU-PRO ${fmt(m.metrics.au_pro)}</span><span>${m.crop ? `${m.resize}→${m.crop}` : m.resize} px</span></div>`;
    return card;
  }));
}

/* Filtra por familia y versión, y ordena: por familia, las líneas base van antes que las variantes. */
function inspectorOrder(items) {
  let out = items.slice();
  if (state.family === "sup") out = out.filter((r) => r.supervised);
  if (state.family === "unsup") out = out.filter((r) => !r.supervised);
  if (state.set === "base") out = out.filter((r) => !r.variant);
  if (state.set === "e9") out = out.filter((r) => r.variant);
  const metric = (r) => r.metrics?.au_pro ?? -1;
  if (state.order === "margin") out.sort((a, b) => (b.margin ?? -99) - (a.margin ?? -99));
  if (state.order === "locate") out.sort((a, b) => metric(b) - metric(a));
  if (state.order === "family") out.sort((a, b) => a.variant - b.variant || b.supervised - a.supervised || metric(b) - metric(a));
  return out;
}

/* Rejilla de tarjetas; ordenadas por familia y con ambas versiones, cada grupo lleva su encabezado. */
function grouped(items, make) {
  const grid = document.createElement("div");
  grid.className = "cards";
  const split = state.order === "family" && items.some((i) => i.variant) && items.some((i) => !i.variant);
  let last = null;
  for (const item of items) {
    if (split && item.variant !== last) {
      last = item.variant;
      const head = document.createElement("div");
      head.className = "cards-head";
      head.innerHTML = item.variant
        ? `<h3>Variantes E9</h3><p>Más resolución y aumento de datos. Se eligieron en VAL después de ver TEST, así que están sin confirmar.</p>`
        : `<h3>Líneas base</h3><p>Congeladas antes de abrir TEST. Son la referencia del estudio y del veredicto conjunto.</p>`;
      grid.append(head);
    }
    grid.append(make(item));
  }
  return grid;
}

/* Decodifica la imagen y el mapa en 8 bits para recolorearlos sin volver a llamar a la API. */
async function decode(item, views) {
  if (item.error) return item;
  const image = views[item.view];
  const level = await loadImage(item.level);
  const { width, height } = image;
  const pixels = readPixels(image, width, height);
  const raw = readPixels(level, width, height);
  const values = new Uint8ClampedArray(width * height);
  for (let i = 0; i < values.length; i += 1) values[i] = raw[4 * i];
  return { ...item, width, height, pixels, values, histogram: histogram(values) };
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

function readPixels(img, width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, width, height);
  return ctx.getImageData(0, 0, width, height).data;
}

function histogram(values) {
  const bins = new Uint32Array(256);
  for (const v of values) bins[v] += 1;
  return bins;
}

/* Corte de la máscara en la escala de 0 a 255 según el tipo de mapa. */
function cutoff(item) {
  if (item.calibrated) return Math.max(1, Math.round(state.prob * 255));
  const target = state.frac * item.values.length;
  let count = 0;
  for (let t = 255; t > 0; t -= 1) {
    count += item.histogram[t];
    if (count >= target) return t;
  }
  return 1;
}

const SIGNAL = [242, 85, 90];

/* Dibuja la capa elegida sobre un lienzo y devuelve el área marcada. */
function paint(canvas, item, layer) {
  const { width, height, pixels, values } = item;
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const out = ctx.createImageData(width, height);
  const data = out.data;
  let area = 0;
  if (layer === "image") {
    data.set(pixels);
  } else if (layer === "heat") {
    const opacity = state.opacity;
    for (let i = 0, p = 0; i < values.length; i += 1, p += 4) {
      const a = (values[i] / 255) ** 1.15 * opacity;
      const g = 0.299 * pixels[p] + 0.587 * pixels[p + 1] + 0.114 * pixels[p + 2];
      data[p] = g * (1 - a) + SIGNAL[0] * a;
      data[p + 1] = g * (1 - a) + SIGNAL[1] * a;
      data[p + 2] = g * (1 - a) + SIGNAL[2] * a;
      data[p + 3] = 255;
    }
  } else {
    const t = cutoff(item);
    const inside = new Uint8Array(values.length);
    if (item.defective) for (let i = 0; i < values.length; i += 1) inside[i] = values[i] >= t ? 1 : 0;
    for (let i = 0, p = 0; i < values.length; i += 1, p += 4) {
      const g = 0.299 * pixels[p] + 0.587 * pixels[p + 1] + 0.114 * pixels[p + 2];
      if (inside[i]) {
        area += 1;
        const x = i % width;
        const edge =
          x === 0 || x === width - 1 || i < width || i >= values.length - width ||
          !inside[i - 1] || !inside[i + 1] || !inside[i - width] || !inside[i + width];
        const a = edge ? 1 : 0.42;
        data[p] = g * (1 - a) + SIGNAL[0] * a;
        data[p + 1] = g * (1 - a) + SIGNAL[1] * a;
        data[p + 2] = g * (1 - a) + SIGNAL[2] * a;
      } else {
        data[p] = data[p + 1] = data[p + 2] = g * (item.defective ? 0.62 : 0.9);
      }
      data[p + 3] = 255;
    }
  }
  ctx.putImageData(out, 0, 0);
  return area / values.length;
}

function visibleResults() {
  if (!state.result) return [];
  return inspectorOrder(state.result.results);
}

function renderVerdict() {
  const items = state.result.results;
  const valid = items.filter((r) => !r.error);
  // El veredicto conjunto cuenta las líneas base; las variantes de E9 se resumen aparte.
  const ok = valid.filter((r) => !r.variant);
  const flagged = ok.filter((r) => r.defective);
  const count = (sup) => {
    const members = ok.filter((r) => r.supervised === sup);
    return [members.filter((r) => r.defective).length, members.length];
  };
  const [supBad, supAll] = count(true);
  const [unsBad, unsAll] = count(false);
  const variants = valid.filter((r) => r.variant);
  const varBad = variants.filter((r) => r.defective).length;
  const share = ok.length ? flagged.length / ok.length : 0;
  const tone = share > 0.5 ? "bad" : share < 0.5 ? "good" : "split";
  const title = { bad: "Probablemente defectuosa", good: "Probablemente normal", split: "Sin consenso" }[tone];
  const limit = 3;
  const rows = valid
    .slice()
    .sort((a, b) => b.margin - a.margin)
    .map((r) => {
      const v = Math.max(-limit, Math.min(limit, r.margin));
      const w = (Math.abs(v) / limit) * 50;
      return `<div class="mrow" data-name="${esc(r.name)}" tabindex="0">
        <span class="mname">${esc(r.label)}<i class="fam ${r.supervised ? "s" : "u"}">${r.supervised ? "S" : "NS"}</i>${r.variant ? `<i class="fam e">E9</i>` : ""}</span>
        <span class="mtrack"><span class="mbar ${r.defective ? "bad" : ""}" style="left:${v >= 0 ? 50 : 50 - w}%;width:${Math.max(w, 0.6)}%"></span></span>
        <span class="mval">${signed(r.margin)}</span>
      </div>`;
    })
    .join("");
  const box = $("#verdict");
  box.className = `panel verdict ${tone}`;
  box.innerHTML = `
    <div class="v-main">
      <p class="eyebrow">Veredicto conjunto</p>
      <div class="v-count"><b>${flagged.length}</b><span>/ ${ok.length}</span></div>
      <h2>${title}</h2>
      <p class="v-sub">líneas base la marcan como defectuosa</p>
      <div class="v-split">
        <div><span class="label">Supervisados</span><b>${supBad}/${supAll}</b><div class="ticks">${ticks(supBad, supAll)}</div></div>
        <div><span class="label">No supervisados</span><b>${unsBad}/${unsAll}</b><div class="ticks">${ticks(unsBad, unsAll)}</div></div>
      </div>${
        variants.length
          ? `<div class="v-extra"><span class="label">Variantes E9, sin confirmar</span><b>${varBad}/${variants.length}</b><div class="ticks">${ticks(varBad, variants.length)}</div></div>`
          : ""
      }
      <p class="v-meta">${state.result.width} × ${state.result.height} px<br>servidor ${fmt(state.result.server_ms / 1000, 1)} s · total ${fmt(state.result.seconds, 1)} s${
        items.length > valid.length ? ` · <span class="warn">${items.length - valid.length} con error</span>` : ""
      }</p>
    </div>
    <div class="v-chart">
      <div class="mhead"><span>Normal</span><span>umbral</span><span>Defectuosa</span></div>
      ${rows}
      <p class="v-axis">Margen en órdenes de magnitud respecto al umbral de VAL, recortado a ±3.</p>
    </div>`;
  box.hidden = false;
  $$(".mrow", box).forEach((row) => {
    const open = () => openViewer(row.dataset.name);
    row.addEventListener("click", open);
    row.addEventListener("keydown", (e) => e.key === "Enter" && open());
  });
}

const ticks = (bad, all) => Array.from({ length: all }, (_, i) => `<i class="${i < bad ? "on" : ""}"></i>`).join("");

function renderCards() {
  if (!state.result) return;
  $("#cards").replaceChildren(grouped(visibleResults(), card));
}

function card(item) {
  const node = document.createElement("article");
  node.className = `card ${item.error ? "failed" : item.defective ? "bad" : "good"} ${item.variant ? "variant" : ""}`;
  node.tabIndex = 0;
  const head = `
    <header>
      <div><h3>${esc(item.label)}${item.variant ? `<span class="e9">E9</span>` : ""}</h3><span class="fam-label">${family(item.name)}</span></div>
      ${item.error ? `<span class="pill warn">Error</span>` : `<span class="pill ${item.defective ? "bad" : ""}">${item.defective ? "Defectuosa" : "Normal"}</span>`}
    </header>`;
  if (item.error) {
    node.innerHTML = `${head}<p class="err">${esc(item.error)}</p>`;
    return node;
  }
  node.innerHTML = `
    ${head}
    <div class="frame"><canvas></canvas><span class="corner"></span></div>
    <dl class="stats">
      <div><dt>Puntuación</dt><dd>${sci(item.score)}</dd></div>
      <div><dt>Umbral</dt><dd>${sci(item.threshold)}</dd></div>
      <div><dt>Margen</dt><dd class="${item.defective ? "bad" : ""}">${signed(item.margin)}</dd></div>
    </dl>
    <div class="card-foot">
      <span title="AU-PRO medio en TEST">AU-PRO ${fmt(item.metrics?.au_pro)}</span>
      <span>${fmt(item.ms, 0)} ms</span>
    </div>`;
  const canvas = $("canvas", node);
  item.canvas = canvas;
  item.corner = $(".corner", node);
  drawCard(item);
  const open = () => openViewer(item.name);
  node.addEventListener("click", open);
  node.addEventListener("keydown", (e) => e.key === "Enter" && open());
  return node;
}

function drawCard(item) {
  if (!item.canvas) return;
  const area = paint(item.canvas, item, state.layer);
  item.corner.textContent =
    state.layer === "mask" ? (item.defective ? `${fmt(100 * area, 1)} % del área` : "Sin máscara") : state.layer === "heat" ? "Mapa" : "Imagen";
}

let pending = false;
function redrawLayers() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => {
    pending = false;
    if (!state.result) return;
    state.result.results.forEach((item) => !item.error && drawCard(item));
    if (state.viewer) renderViewer();
  });
}

/* ---------- Visor ampliado ---------- */

const viewer = $("#viewer");

function openViewer(name) {
  state.viewer = name;
  renderViewer();
  if (!viewer.open) viewer.showModal();
}

function renderViewer() {
  const list = visibleResults().filter((r) => !r.error);
  const item = list.find((r) => r.name === state.viewer) ?? state.result?.results.find((r) => r.name === state.viewer);
  if (!item || item.error) return;
  $("#viewer-title").textContent = item.variant ? `${item.label} · E9` : item.label;
  $("#viewer-family").textContent = `${family(item.name)} · semilla ${item.seed}${item.variant ? " · variante sin confirmar" : ""}`;
  paint($("#viewer-base"), item, "image");
  const layer = state.layer === "image" ? "heat" : state.layer;
  const area = paint($("#viewer-layer"), item, layer);
  $("#viewer-layer-caption").textContent =
    layer === "heat"
      ? item.calibrated
        ? "Probabilidad de defecto por píxel"
        : "Mapa normalizado en esta imagen"
      : item.defective
        ? `Máscara · ${fmt(100 * area, 1)} % del área · ${item.calibrated ? `p ≥ ${fmt(state.prob, 2)}` : `${fmt(100 * state.frac, 1)} % más alto`}`
        : "Sin máscara: el modelo declara la tapa normal";
  const m = summaryOf(item.name);
  const base = summaryOf(baseOf(item.name));
  // En una variante se compara con su línea base; en el resto, media y desviación.
  const metricRow = (key) => {
    const s = m[key];
    if (!s) return "";
    if (item.variant) return `<tr><th>${METRICS[key].name}</th><td class="num muted">${fmt(base[key]?.mean)}</td><td class="num">${fmt(s.mean)}</td></tr>`;
    return `<tr><th>${METRICS[key].name}</th><td class="num">${fmt(s.mean)}</td><td class="num muted">± ${fmt(s.std)}</td></tr>`;
  };
  $("#viewer-side").innerHTML = `
    <div class="v-verdict ${item.defective ? "bad" : ""}">
      <span class="pill ${item.defective ? "bad" : ""}">${item.defective ? "Defectuosa" : "Normal"}</span>
      <span class="v-margin">${signed(item.margin)}<small>órdenes de magnitud</small></span>
    </div>
    <dl class="kv">
      <dt>Puntuación</dt><dd>${sci(item.score)}</dd>
      <dt>Umbral (VAL)</dt><dd>${sci(item.threshold)}</dd>
      <dt>Entrada</dt><dd>${item.crop ? `${item.resize} → ${item.crop}` : item.resize} px</dd>
      <dt>Inferencia</dt><dd>${fmt(item.ms, 0)} ms</dd>
      <dt>Corrida</dt><dd class="mono" title="${esc(item.run_id)}">${esc(item.run_id)}</dd>
    </dl>
    <p class="v-desc">${esc(item.description)}</p>
    <p class="label">En TEST · tres semillas</p>
    <table class="data compact">${item.variant ? `<thead><tr><th></th><th class="num">Base</th><th class="num">E9</th></tr></thead>` : ""}<tbody>
      ${["image_auroc", "f1", "specificity", "pixel_ap", "au_pro", "dice"].map(metricRow).join("")}
    </tbody></table>`;
  const index = list.findIndex((r) => r.name === item.name);
  $("#viewer-prev").disabled = index <= 0;
  $("#viewer-next").disabled = index < 0 || index >= list.length - 1;
  $("#viewer-prev").onclick = () => index > 0 && openViewer(list[index - 1].name);
  $("#viewer-next").onclick = () => index < list.length - 1 && openViewer(list[index + 1].name);
}

$("#viewer-close").addEventListener("click", () => viewer.close());
viewer.addEventListener("close", () => (state.viewer = null));
viewer.addEventListener("click", (event) => event.target === viewer && viewer.close());
viewer.addEventListener("keydown", (event) => {
  if (event.key === "ArrowLeft") $("#viewer-prev").click();
  if (event.key === "ArrowRight") $("#viewer-next").click();
});

/* ---------- Datos del estudio ---------- */

/* Resumen por modelo y métrica: media, desviación, intervalo y valores por semilla. */
function buildSummary(study) {
  const out = {};
  const put = (model, key, values) => {
    const n = values.length;
    const m = mean(values);
    const s = sd(values);
    const t = { 2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776 }[n] ?? 1.96;
    out[model] ??= {};
    out[model][key] = { mean: m, std: s, low: m - (t * s) / Math.sqrt(n), high: m + (t * s) / Math.sqrt(n), values, n };
  };
  const planned = new Set(Object.values(study.plans).flat());
  const runs = study.runs.filter((r) => planned.has(r.run));
  const models = [...new Set(runs.map((r) => r.model))];
  for (const model of models) {
    const rows = runs.filter((r) => r.model === model);
    for (const key of Object.keys(METRICS)) {
      if (key === "fit_minutes") put(model, key, rows.map((r) => r.fit_seconds / 60));
      else if (rows[0][key] != null) put(model, key, rows.map((r) => r[key]));
    }
    // Especificidad por corrida a partir de los falsos positivos por fecha.
    const spec = rows
      .map((r) => {
        const dates = study.by_date.filter((d) => d.run === r.run);
        const normals = dates.reduce((a, d) => a + d.normal, 0);
        return normals ? 1 - dates.reduce((a, d) => a + d.false_positives, 0) / normals : null;
      })
      .filter((v) => v != null);
    if (spec.length) put(model, "specificity", spec);
    const overlap = study.overlap.filter((o) => o.model === model);
    if (overlap.length) {
      put(model, "dice", overlap.map((o) => o.dice));
      put(model, "iou", overlap.map((o) => o.iou));
    }
  }
  // Variantes de E9: sus corridas vienen de training/runs.csv, con la condición como nombre del modelo.
  const first = runs[0]?.run;
  const dates = study.by_date.filter((d) => d.run === first);
  const normals = dates.reduce((a, d) => a + d.normal, 0);
  const positives = dates.reduce((a, d) => a + d.defect, 0);
  const variantRuns = (study.training ?? []).filter((r) => r.condition !== "reference");
  for (const condition of new Set(variantRuns.map((r) => r.condition))) {
    const rows = variantRuns.filter((r) => r.condition === condition);
    for (const key of Object.keys(METRICS)) {
      if (key === "fit_minutes") put(condition, key, rows.map((r) => r.fit_seconds / 60));
      else if (rows[0][key] != null) put(condition, key, rows.map((r) => r[key]));
    }
    // Sin tabla por fecha: los falsos positivos salen de la precisión y la exhaustividad.
    if (normals) {
      put(condition, "specificity", rows.map((r) => {
        const tp = r.recall * positives;
        return 1 - (r.precision > 0 ? tp / r.precision - tp : 0) / normals;
      }));
    }
    if (rows[0].dice_fixed != null) put(condition, "dice", rows.map((r) => r.dice_fixed));
  }
  // Las medias de results/ prevalecen: el intervalo publicado usa la misma t de Student.
  for (const row of study.summary) {
    const target = out[row.model]?.[row.variable];
    if (target) Object.assign(target, { mean: row.mean, std: row.std, low: row.ci_low, high: row.ci_high });
  }
  return out;
}

const summaryOf = (name) => state.summary?.[name] ?? {};
const modelOrder = () =>
  state.models
    .map((m) => m.name)
    .filter((n) => state.summary?.[n] && !isVar(n))
    .sort((a, b) => isSup(b) - isSup(a) || (summaryOf(b).au_pro?.mean ?? 0) - (summaryOf(a).au_pro?.mean ?? 0));

function best(key, names = modelOrder()) {
  const values = names.map((n) => summaryOf(n)[key]?.mean).filter((v) => v != null);
  if (!values.length) return null;
  return METRICS[key]?.up === false ? Math.min(...values) : Math.max(...values);
}

/* ---------- Resultados ---------- */

function drawKpis() {
  const top = (key) => {
    const names = modelOrder().filter((n) => summaryOf(n)[key]);
    const winner = names.reduce((a, b) =>
      (METRICS[key].up === false ? summaryOf(b)[key].mean < summaryOf(a)[key].mean : summaryOf(b)[key].mean > summaryOf(a)[key].mean) ? b : a,
    );
    const runnerUnsup = names.filter((n) => !isSup(n)).reduce((a, b) => (summaryOf(b)[key].mean > summaryOf(a)[key].mean ? b : a), names.find((n) => !isSup(n)));
    return { winner, s: summaryOf(winner)[key], unsup: runnerUnsup && summaryOf(runnerUnsup)[key], unsupName: runnerUnsup };
  };
  const cards = [
    ["image_auroc", "Mejor detección", (k) => `Mejor no supervisado: ${label(k.unsupName)}, ${fmt(k.unsup.mean)}`],
    ["au_pro", "Mejor localización por región", (k) => `Mejor no supervisado: ${label(k.unsupName)}, ${fmt(k.unsup.mean)}`],
    ["pixel_ap", "Mejor precisión por píxel", (k) => `${fmt(k.s.mean / k.unsup.mean, 1)} × el mejor no supervisado`],
    ["latency_p50_ms", "Inferencia más rápida", () => "p50 en GPU con lote 1"],
  ];
  $("#kpis").innerHTML = cards
    .map(([key, title, note]) => {
      const k = top(key);
      const unit = METRICS[key].unit ? ` <small>${METRICS[key].unit}</small>` : "";
      return `<div class="kpi">
        <span class="label">${title}</span>
        <b>${fmt(k.s.mean, METRICS[key].d)}${unit}</b>
        <span class="kpi-model">${esc(label(k.winner))} · ${METRICS[key].name}</span>
        <span class="kpi-note">${esc(note(k))}</span>
      </div>`;
    })
    .join("");
}

function svg(tag, attrs = {}, parent) {
  const el = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (parent) parent.append(el);
  return el;
}

/* Ancho real del contenedor: el SVG se dibuja a escala 1 para que el texto mida lo que dice el CSS. */
const width = (host) => Math.max(300, Math.round(host.clientWidth || 640));

function niceDomain(lo, hi, pad = 0.06) {
  const span = hi - lo || 0.1;
  return [lo - span * pad, hi + span * pad];
}

function ticksFor([lo, hi], count = 5) {
  const step = (hi - lo) / count;
  const magnitude = 10 ** Math.floor(Math.log10(step));
  const nice = [1, 2, 2.5, 5, 10].map((f) => f * magnitude).find((s) => s >= step) ?? step;
  const out = [];
  for (let v = Math.ceil(lo / nice) * nice; v <= hi + 1e-9; v += nice) out.push(+v.toFixed(10));
  return out;
}

function drawScatter() {
  const host = $("#scatter");
  const names = modelOrder();
  const yKey = state.scatterY;
  const W = width(host);
  const H = Math.round(Math.min(440, Math.max(340, W * 0.72)));
  const m = { t: 16, r: W < 480 ? 124 : 150, b: 46, l: 50 };
  const xs = names.map((n) => summaryOf(n).image_auroc);
  const ys = names.map((n) => summaryOf(n)[yKey]);
  // El eje x se ajusta a las medias: la desviación de DRAEM-Ref aplastaría al resto.
  const xd = [Math.floor((Math.min(...xs.map((s) => s.mean)) - 0.006) * 200) / 200, 1.0015];
  const yd = niceDomain(Math.min(...ys.map((s) => s.mean - s.std)), Math.max(...ys.map((s) => s.mean + s.std)), 0.08);
  yd[0] = Math.max(0, yd[0]);
  yd[1] = Math.min(yKey === "pixel_auroc" ? 1 : yd[1], Math.max(yd[1], 0));
  const clampX = (v) => Math.min(Math.max(v, xd[0]), xd[1]);
  const clampY = (v) => Math.min(Math.max(v, yd[0]), yd[1]);
  const x = (v) => m.l + ((clampX(v) - xd[0]) / (xd[1] - xd[0])) * (W - m.l - m.r);
  const y = (v) => H - m.b - ((clampY(v) - yd[0]) / (yd[1] - yd[0])) * (H - m.t - m.b);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `I-AUROC frente a ${METRICS[yKey].name}` });
  const axes = svg("g", { class: "axes" }, root);
  for (const v of ticksFor(xd, 5)) {
    svg("line", { x1: x(v), x2: x(v), y1: m.t, y2: H - m.b, class: "grid" }, axes);
    svg("text", { x: x(v), y: H - m.b + 18, class: "tick", "text-anchor": "middle" }, axes).textContent = fmt(v, 3);
  }
  for (const v of ticksFor(yd, 5)) {
    svg("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), class: "grid" }, axes);
    svg("text", { x: m.l - 8, y: y(v) + 4, class: "tick", "text-anchor": "end" }, axes).textContent = fmt(v, 2);
  }
  svg("text", { x: W - m.r, y: H - 8, class: "axis-title", "text-anchor": "end" }, axes).textContent = "I-AUROC · detección →";
  svg("text", { x: 12, y: m.t, class: "axis-title", transform: `rotate(-90 12 ${m.t})`, "text-anchor": "end" }, axes).textContent = `${METRICS[yKey].name} · localización →`;
  // Etiquetas en una columna a la derecha, ordenadas por altura y sin solaparse.
  const gap = 15;
  const labels = names.map((n) => ({ n, y: y(summaryOf(n)[yKey].mean) })).sort((a, b) => a.y - b.y);
  labels.forEach((l, i) => (l.ly = Math.max(l.y, i ? labels[i - 1].ly + gap : m.t + 4)));
  for (let i = labels.length - 1; i >= 0; i -= 1) {
    const limit = i === labels.length - 1 ? H - m.b : labels[i + 1].ly - gap;
    labels[i].ly = Math.min(labels[i].ly, limit);
  }
  const labelY = Object.fromEntries(labels.map((l) => [l.n, l.ly]));
  const groups = {};
  const highlight = (name, on) => {
    Object.entries(groups).forEach(([n, g]) => g.classList.toggle("dim", on && n !== name));
  };
  for (const name of names) {
    const sx = summaryOf(name).image_auroc;
    const sy = summaryOf(name)[yKey];
    const g = svg("g", { class: `pt ${isSup(name) ? "sup" : "uns"}`, tabindex: 0 }, root);
    groups[name] = g;
    const px = x(sx.mean);
    const py = y(sy.mean);
    svg("line", { x1: x(sx.mean - sx.std), x2: x(sx.mean + sx.std), y1: py, y2: py, class: "err" }, g);
    svg("line", { x1: px, x2: px, y1: y(sy.mean - sy.std), y2: y(sy.mean + sy.std), class: "err" }, g);
    const lx = W - m.r + 14;
    svg("path", { d: `M${px + 7},${py} L${W - m.r - 4},${py} L${lx - 4},${labelY[name]}`, class: "leader" }, g);
    svg("circle", { cx: px, cy: py, r: 5.5 }, g);
    svg("text", { x: lx, y: labelY[name], class: "pt-label" }, g).textContent = label(name);
    const html = `<b>${esc(label(name))}</b><span>${family(name)}</span><table>
      <tr><td>I-AUROC</td><td>${fmt(sx.mean)} ± ${fmt(sx.std)}</td></tr>
      <tr><td>${METRICS[yKey].name}</td><td>${fmt(sy.mean)} ± ${fmt(sy.std)}</td></tr></table>`;
    g.addEventListener("mousemove", (e) => {
      showTip(e, html);
      highlight(name, true);
    });
    g.addEventListener("mouseleave", () => {
      hideTip();
      highlight(name, false);
    });
  }
  host.replaceChildren(root);
}

function drawDots() {
  const host = $("#dots");
  const key = state.metric;
  const meta = METRICS[key];
  const names = modelOrder()
    .filter((n) => summaryOf(n)[key])
    .sort((a, b) => (meta.up === false ? 1 : -1) * (summaryOf(a)[key].mean - summaryOf(b)[key].mean));
  const W = width(host);
  const row = 30;
  const m = { t: 10, r: 66, b: 34, l: W < 480 ? 128 : 150 };
  const H = m.t + m.b + row * names.length;
  const all = names.flatMap((n) => [summaryOf(n)[key].low, summaryOf(n)[key].high, ...summaryOf(n)[key].values]).filter(Number.isFinite);
  const d = niceDomain(Math.min(...all), Math.max(...all), 0.05);
  if (meta.unit == null && d[1] > 1 && Math.max(...all) <= 1) d[1] = 1;
  if (d[0] < 0 && Math.min(...all) >= 0) d[0] = 0;
  const x = (v) => m.l + ((Math.min(Math.max(v, d[0]), d[1]) - d[0]) / (d[1] - d[0])) * (W - m.l - m.r);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": meta.name });
  for (const v of ticksFor(d, 5)) {
    svg("line", { x1: x(v), x2: x(v), y1: m.t, y2: H - m.b, class: "grid" }, root);
    svg("text", { x: x(v), y: H - m.b + 18, class: "tick", "text-anchor": "middle" }, root).textContent = fmt(v, meta.d > 2 ? 2 : meta.d);
  }
  names.forEach((name, i) => {
    const s = summaryOf(name)[key];
    const cy = m.t + row * i + row / 2;
    const g = svg("g", { class: `dot-row ${isSup(name) ? "sup" : "uns"}` }, root);
    svg("rect", { x: 0, y: cy - row / 2, width: W, height: row, class: "hit" }, g);
    svg("text", { x: m.l - 12, y: cy + 4, class: "row-label", "text-anchor": "end" }, g).textContent = label(name);
    svg("line", { x1: x(s.low), x2: x(s.high), y1: cy, y2: cy, class: "ci" }, g);
    for (const v of s.values) svg("circle", { cx: x(v), cy, r: 2.6, class: "seed" }, g);
    svg("rect", { x: x(s.mean) - 1.5, y: cy - 8, width: 3, height: 16, class: "mean" }, g);
    svg("text", { x: W - m.r + 10, y: cy + 4, class: "row-value" }, g).textContent = fmt(s.mean, meta.d);
    const html = `<b>${esc(label(name))}</b><span>${meta.name}${meta.unit ? ` (${meta.unit})` : ""}</span><table>
      <tr><td>Media</td><td>${fmt(s.mean, meta.d)}</td></tr><tr><td>DE</td><td>${fmt(s.std, meta.d)}</td></tr>
      <tr><td>IC 95 %</td><td>${fmt(s.low, meta.d)} – ${fmt(s.high, meta.d)}</td></tr>
      <tr><td>Semillas</td><td>${s.values.map((v) => fmt(v, meta.d)).join(" · ")}</td></tr></table>`;
    g.addEventListener("mousemove", (e) => showTip(e, html));
    g.addEventListener("mouseleave", hideTip);
  });
  host.replaceChildren(root);
}

const TABLE_COLUMNS = ["image_auroc", "image_ap", "f1", "precision", "recall", "specificity", "pixel_auroc", "pixel_ap", "au_pro", "dice"];

function cell(s, key) {
  if (!s) return `<td class="num muted">—</td>`;
  const d = METRICS[key].d;
  const top = Math.abs(s.mean - best(key)) < 10 ** -(d + 1) * 5;
  const extra =
    state.spread === "sd" ? `<small>± ${fmt(s.std, d)}</small>` : state.spread === "ci" ? `<small>${fmt(s.low, d)}–${fmt(s.high, d)}</small>` : "";
  return `<td class="num ${top ? "best" : ""}">${fmt(s.mean, d)}${extra}</td>`;
}

function drawResultsTable() {
  const table = $("#results-table");
  let names = modelOrder();
  const { key, dir } = state.sort;
  if (key) names = names.slice().sort((a, b) => dir * ((summaryOf(a)[key]?.mean ?? -1) - (summaryOf(b)[key]?.mean ?? -1)));
  const groups = { Imagen: 0, Píxel: 0 };
  TABLE_COLUMNS.forEach((k) => (groups[METRICS[k].group] += 1));
  // Sin orden elegido, las filas se agrupan por familia; al ordenar, se mezclan.
  const row = (n) => `<tr><th scope="row" title="${esc(state.byName[n]?.description ?? "")}">${esc(label(n))}${
    key ? `<span class="fam-tag">${isSup(n) ? "S" : "NS"}</span>` : ""
  }</th>${TABLE_COLUMNS.map((k) => cell(summaryOf(n)[k], k)).join("")}</tr>`;
  const section = (title) => `<tr class="section"><th colspan="${TABLE_COLUMNS.length + 1}">${title}</th></tr>`;
  const body = key
    ? names.map(row).join("")
    : section("Supervisados") + names.filter(isSup).map(row).join("") + section("No supervisados") + names.filter((n) => !isSup(n)).map(row).join("");
  table.innerHTML = `
    <thead>
      <tr class="group-row"><th></th><th colspan="${groups.Imagen}" class="group">Imagen · umbral de VAL</th><th colspan="${groups.Píxel}" class="group">Píxel</th></tr>
      <tr><th>Modelo</th>${TABLE_COLUMNS.map(
        (k) => `<th class="num sortable ${key === k ? (dir > 0 ? "asc" : "desc") : ""}" data-key="${k}" tabindex="0" aria-sort="${key === k ? (dir > 0 ? "ascending" : "descending") : "none"}">${METRICS[k].short ?? METRICS[k].name}</th>`,
      ).join("")}</tr>
    </thead>
    <tbody>${body}</tbody>`;
  $$("th.sortable", table).forEach((th) => {
    const sort = () => {
      const k = th.dataset.key;
      state.sort = { key: k, dir: state.sort.key === k ? -state.sort.dir : -1 };
      drawResultsTable();
    };
    th.addEventListener("click", sort);
    th.addEventListener("keydown", (e) => e.key === "Enter" && sort());
  });
}

function drawCostTable() {
  const cols = ["fit_minutes", "latency_p50_ms", "latency_p95_ms", "images_per_second", "peak_reserved_gib", "inference_peak_gib"];
  const names = modelOrder().slice().sort((a, b) => summaryOf(a).latency_p50_ms.mean - summaryOf(b).latency_p50_ms.mean);
  $("#cost-table").innerHTML = `
    <thead><tr><th>Modelo</th>${cols
      .map((k) => `<th class="num">${METRICS[k].short ?? METRICS[k].name}${METRICS[k].unit ? ` <span class="unit">${METRICS[k].unit}</span>` : ""}</th>`)
      .join("")}</tr></thead>
    <tbody>${names
      .map(
        (n) => `<tr><th scope="row">${esc(label(n))}</th>${cols
          .map((k) => {
            const s = summaryOf(n)[k];
            if (!s) return `<td class="num muted">—</td>`;
            const top = Math.abs(s.mean - best(k, names)) < 1e-9;
            return `<td class="num ${top ? "best" : ""}">${fmt(s.mean, METRICS[k].d)}</td>`;
          })
          .join("")}</tr>`,
      )
      .join("")}</tbody>`;
}

/* ---------- Análisis ---------- */

function drawOverlap() {
  const key = state.overlapMetric;
  const names = [...new Set(state.study.overlap.map((o) => o.model))].sort((a, b) => summaryOf(b)[key].mean - summaryOf(a)[key].mean);
  const W = width($("#overlap"));
  const row = 40;
  const m = { t: 8, r: 70, b: 32, l: 120 };
  const H = m.t + m.b + row * names.length;
  const x = (v) => m.l + v * (W - m.l - m.r);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": key === "dice" ? "Dice" : "IoU" });
  for (const v of [0, 0.2, 0.4, 0.6, 0.8, 1]) {
    svg("line", { x1: x(v), x2: x(v), y1: m.t, y2: H - m.b, class: "grid" }, root);
    svg("text", { x: x(v), y: H - m.b + 18, class: "tick", "text-anchor": "middle" }, root).textContent = fmt(v, 1);
  }
  names.forEach((name, i) => {
    const s = summaryOf(name)[key];
    const cy = m.t + row * i + row / 2;
    const g = svg("g", { class: "dot-row sup" }, root);
    svg("rect", { x: 0, y: cy - row / 2, width: W, height: row, class: "hit" }, g);
    svg("text", { x: m.l - 12, y: cy + 4, class: "row-label", "text-anchor": "end" }, g).textContent = label(name);
    svg("rect", { x: x(0), y: cy - 7, width: x(s.mean) - x(0), height: 14, rx: 2, class: "bar" }, g);
    for (const v of s.values) svg("circle", { cx: x(v), cy, r: 2.6, class: "seed on-bar" }, g);
    svg("text", { x: W - m.r + 10, y: cy + 4, class: "row-value" }, g).textContent = fmt(s.mean);
    g.addEventListener("mousemove", (e) =>
      showTip(e, `<b>${esc(label(name))}</b><span>${key === "dice" ? "Dice" : "IoU"} por semilla</span><table>${state.study.overlap
        .filter((o) => o.model === name)
        .map((o) => `<tr><td>Semilla ${o.seed}</td><td>${fmt(o[key])}</td></tr>`)
        .join("")}</table>`),
    );
    g.addEventListener("mouseleave", hideTip);
  });
  $("#overlap").replaceChildren(root);
  const totals = names.map((n) => {
    const rows = state.study.overlap.filter((o) => o.model === n);
    const sum = (k) => rows.reduce((a, r) => a + r[k], 0) / rows.length;
    return { n, tp: sum("tp"), fp: sum("fp"), fn: sum("fn") };
  });
  $("#overlap-table").innerHTML = `
    <thead><tr><th>Modelo</th><th class="num">VP</th><th class="num">FP</th><th class="num">FN</th><th class="num">Precisión</th><th class="num">Exhaustividad</th></tr></thead>
    <tbody>${totals
      .map(
        (t) => `<tr><th scope="row">${esc(label(t.n))}</th><td class="num">${Math.round(t.tp).toLocaleString("es")}</td><td class="num">${Math.round(t.fp).toLocaleString("es")}</td>
        <td class="num">${Math.round(t.fn).toLocaleString("es")}</td><td class="num">${fmt(t.tp / (t.tp + t.fp))}</td><td class="num">${fmt(t.tp / (t.tp + t.fn))}</td></tr>`,
      )
      .join("")}</tbody>`;
}

function drawForest() {
  const metric = state.pairedMetric;
  const rows = state.study.paired.filter((p) => p.metric === metric);
  const W = width($("#forest"));
  const row = 44;
  const m = { t: 22, r: 92, b: 34, l: W < 480 ? 150 : 190 };
  const H = m.t + m.b + row * rows.length;
  const lim = Math.max(0.1, ...rows.flatMap((r) => [Math.abs(r.low), Math.abs(r.high)])) * 1.1;
  const x = (v) => m.l + ((v + lim) / (2 * lim)) * (W - m.l - m.r);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Contrastes pareados" });
  for (const v of ticksFor([-lim, lim], 6)) {
    svg("line", { x1: x(v), x2: x(v), y1: m.t, y2: H - m.b, class: v === 0 ? "zero" : "grid" }, root);
    svg("text", { x: x(v), y: H - m.b + 18, class: "tick", "text-anchor": "middle" }, root).textContent = `${v > 0 ? "+" : ""}${fmt(100 * v, 0)}`;
  }
  svg("text", { x: x(-lim), y: 12, class: "axis-title" }, root).textContent = "← mejor el segundo";
  svg("text", { x: x(lim), y: 12, class: "axis-title", "text-anchor": "end" }, root).textContent = "mejor el primero →";
  rows.forEach((r, i) => {
    const cy = m.t + row * i + row / 2;
    const clear = r.low > 0 || r.high < 0;
    const g = svg("g", { class: `forest-row ${clear ? "clear" : ""}` }, root);
    svg("rect", { x: 0, y: cy - row / 2, width: W, height: row, class: "hit" }, g);
    const t = svg("text", { x: m.l - 14, y: cy - 2, class: "row-label", "text-anchor": "end" }, g);
    t.textContent = label(r.left);
    svg("text", { x: m.l - 14, y: cy + 13, class: "row-sub", "text-anchor": "end" }, g).textContent = `frente a ${label(r.right)}`;
    svg("line", { x1: x(r.low), x2: x(r.high), y1: cy, y2: cy, class: "ci" }, g);
    svg("rect", { x: x(r.delta) - 5, y: cy - 5, width: 10, height: 10, class: "est", transform: `rotate(45 ${x(r.delta)} ${cy})` }, g);
    svg("text", { x: W - m.r + 12, y: cy + 4, class: "row-value" }, g).textContent = `${signed(100 * r.delta, 1)} pp`;
    const html = `<b>${esc(label(r.left))} − ${esc(label(r.right))}</b><span>${metric === "specificity" ? "Especificidad" : "Sensibilidad"}, ${r.images} imágenes</span><table>
      <tr><td>Diferencia</td><td>${signed(100 * r.delta, 1)} pp</td></tr>
      <tr><td>IC 95 %</td><td>${signed(100 * r.low, 1)} a ${signed(100 * r.high, 1)} pp</td></tr></table>`;
    g.addEventListener("mousemove", (e) => showTip(e, html));
    g.addEventListener("mouseleave", hideTip);
  });
  $("#forest").replaceChildren(root);
  $("#forest-note").textContent =
    metric === "specificity"
      ? "Con solo 12 normales en TEST, cada imagen mueve la especificidad 8,3 puntos; los intervalos son amplios y exploratorios."
      : "Casi todos los modelos detectan las 75 defectuosas, así que las diferencias de sensibilidad son de una imagen o menos.";
}

function drawDates() {
  const rows = state.study.by_date;
  const planned = new Set(Object.values(state.study.plans).flat());
  const dates = [...new Set(rows.map((r) => r.capture_date))].sort();
  const counts = Object.fromEntries(dates.map((d) => {
    const r = rows.find((x) => x.capture_date === d);
    return [d, { normal: r.normal, defect: r.defect }];
  }));
  const names = modelOrder();
  const fmtDate = (d) => new Date(`${d}T12:00:00`).toLocaleDateString("es", { day: "numeric", month: "short", year: "numeric" });
  const cellOf = (name, date) => {
    const sel = rows.filter((r) => r.model === name && r.capture_date === date && planned.has(r.run));
    // Media por semilla: cada corrida decide una vez sobre cada imagen de la fecha.
    const runs = sel.length || 1;
    const fn = sel.reduce((a, r) => a + r.false_negatives, 0) / runs;
    const fp = sel.reduce((a, r) => a + r.false_positives, 0) / runs;
    const defects = counts[date].defect;
    const normals = counts[date].normal;
    const part = (errors, total, tag) => {
      if (!total) return `<span class="na">—</span>`;
      const rate = errors / total;
      const shown = Number.isInteger(errors) ? errors : fmt(errors, 1);
      return `<span class="err-cell ${rate * 1.6 > 0.55 ? "hot" : ""}" style="--a:${Math.min(1, rate * 1.6)}" title="${tag}: ${shown} de ${total} imágenes por semilla (${pct(rate, 1)})"><b>${shown}</b><small>/${total}</small></span>`;
    };
    return `<td class="num">${part(fn, defects, "Falsos negativos")}</td><td class="num">${part(fp, normals, "Falsos positivos")}</td>`;
  };
  $("#dates-table").innerHTML = `
    <thead>
      <tr class="group-row"><th></th>${dates
        .map((d) => `<th colspan="2" class="group">${fmtDate(d)}<small>${counts[d].defect} defectuosas · ${counts[d].normal} normales</small></th>`)
        .join("")}</tr>
      <tr><th>Modelo</th>${dates.map(() => `<th class="num">FN</th><th class="num">FP</th>`).join("")}</tr>
    </thead>
    <tbody>${names.map((n) => `<tr><th scope="row">${esc(label(n))}</th>${dates.map((d) => cellOf(n, d)).join("")}</tr>`).join("")}</tbody>`;
}

function drawWindows() {
  const rows = state.study.windows;
  const keys = ["pixel_auroc", "pixel_ap", "au_pro"];
  const by = (view) => rows.filter((r) => r.view === view);
  const stat = (view, k) => {
    const v = by(view).map((r) => r[k]);
    return { m: mean(v), s: sd(v) };
  };
  $("#windows-table").innerHTML = `
    <thead><tr><th>Vista</th>${keys.map((k) => `<th class="num">${METRICS[k].name}</th>`).join("")}</tr></thead>
    <tbody>
      ${[["full", "Imagen completa"], ["windows", "Cuatro ventanas"]]
        .map(([v, name]) => `<tr><th scope="row">${name}</th>${keys
          .map((k) => {
            const s = stat(v, k);
            const top = v === "full" ? s.m >= stat("windows", k).m : s.m > stat("full", k).m;
            return `<td class="num ${top ? "best" : ""}">${fmt(s.m)}<small>± ${fmt(s.s)}</small></td>`;
          })
          .join("")}</tr>`)
        .join("")}
      <tr class="delta"><th scope="row">Diferencia</th>${keys
        .map((k) => {
          const d = stat("windows", k).m - stat("full", k).m;
          return `<td class="num">${signed(d, 3)}<small>${signed((100 * d) / stat("full", k).m, 0)} %</small></td>`;
        })
        .join("")}</tr>
    </tbody>`;
}

/* ---------- Mejoras ---------- */

const RECIPES = {
  "unet-r768-aug": "768 px · lote 4 · aumento",
  "upernet-r512-b4-aug": "512 px · lote 4 · aumento",
  "segformer-r512-aug": "512 px · aumento",
  "deeplabv3plus-r512-aug": "512 px · aumento",
  "dinomaly-r672": "672 px, recorte de 588",
  "patchcore-r512": "512 px",
};
const SYNTHETIC = {
  "unet-project": ["U-Net", "E4 · con pares sintéticos"],
  "segformer-project": ["SegFormer", "E4 · con pares sintéticos"],
  "draem-project": ["DRAEM-Proyecto", "E4 · solo pares, sin su síntesis"],
  "draem-mixed": ["DRAEM mixta", "E4 · pares y síntesis propia"],
};
const NORMALS = { 0.1: 8, 0.25: 21, 0.5: 42, 1: 85 };
const metricName = (key) => (key === "dice_fixed" ? "Dice" : METRICS[key]?.name ?? key);
const clearOf = (r) => r.ci_low > 0 || r.ci_high < 0;

function drawGainKpis() {
  const deltas = state.study.training_deltas ?? [];
  if (!deltas.length) return;
  const auPro = deltas.filter((d) => d.metric === "au_pro");
  const top = auPro.reduce((a, b) => (b.mean > a.mean ? b : a));
  const bestVariant = Object.keys(RECIPES).filter((n) => summaryOf(n).au_pro).reduce((a, b) => (summaryOf(b).au_pro.mean > summaryOf(a).au_pro.mean ? b : a));
  // La arquitectura de cada variante sale de sus corridas, no de los modelos cargados en la API.
  const baseOf = (condition) => (state.study.training ?? []).find((r) => r.condition === condition)?.model ?? condition;
  const spec = (n) => summaryOf(n).specificity?.mean;
  const h3 = (state.study.anova ?? []).find((r) => r.scale === "value" && r.source === "interaction");
  const h2 = (state.study.synthetic ?? []).find((r) => r.variant === "draem-project" && r.metric === "au_pro");
  const cards = [
    ["Mejor localización", fmt(summaryOf(bestVariant).au_pro.mean), `${label(baseOf(bestVariant))} E9 · AU-PRO`, `Su línea base: ${fmt(summaryOf(baseOf(bestVariant)).au_pro?.mean)}`],
    ["Mayor ganancia de AU-PRO", signed(top.mean, 3), `${label(top.model)} · ${RECIPES[top.condition]}`, spec(top.condition) != null ? `Especificidad ${fmt(spec(top.model), 2)} → ${fmt(spec(top.condition), 2)}` : ""],
    h3 && ["Escasez de normales · H3", `p = ${fmt(h3.p, 2)}`, "Interacción arquitectura × fracción", `F(${h3.df}, 32) = ${fmt(h3.f, 2)} · no se apoya`],
    h2 && ["Pares sintéticos · H2", signed(h2.mean, 3), "AU-PRO de DRAEM-Proyecto", `IC 95 % ${signed(h2.ci_low, 3)} a ${signed(h2.ci_high, 3)} · no se apoya`],
  ].filter(Boolean);
  $("#gain-kpis").innerHTML = cards
    .map(([title, value, model, note]) => `<div class="kpi"><span class="label">${title}</span><b>${value}</b><span class="kpi-model">${esc(model)}</span><span class="kpi-note">${esc(note)}</span></div>`)
    .join("");
}

/* Pesa de la línea base a la variante y, a la derecha, la diferencia pareada con su intervalo. */
function drawTraining() {
  const host = $("#training");
  const key = state.trainingMetric;
  const runs = state.study.training ?? [];
  const avg = (model, condition) => mean(runs.filter((r) => r.model === model && r.condition === condition).map((r) => r[key]));
  const rows = (state.study.training_deltas ?? [])
    .filter((d) => d.metric === key)
    .map((d) => ({ ...d, from: avg(d.model, "reference"), to: avg(d.model, d.condition) }))
    .sort((a, b) => b.mean - a.mean);
  const W = width(host);
  const narrow = W < 640;
  const row = 46;
  const m = { t: 30, r: 64, b: 34, l: narrow ? 118 : 170 };
  const H = m.t + m.b + row * rows.length;
  const split = m.l + (W - m.l - m.r) * 0.56;
  const gap = 28;
  const values = rows.flatMap((r) => [r.from, r.to]);
  const d1 = niceDomain(Math.min(...values), Math.max(...values), 0.08);
  if (d1[1] > 1) d1[1] = 1;
  const x1 = (v) => m.l + ((v - d1[0]) / (d1[1] - d1[0])) * (split - m.l);
  const lim = Math.max(0.02, ...rows.flatMap((r) => [Math.abs(r.ci_low), Math.abs(r.ci_high)])) * 1.1;
  const x2 = (v) => split + gap + ((v + lim) / (2 * lim)) * (W - m.r - split - gap);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${metricName(key)}: línea base frente a variante E9` });
  for (const v of ticksFor(d1, narrow ? 3 : 5)) {
    svg("line", { x1: x1(v), x2: x1(v), y1: m.t, y2: H - m.b, class: "grid" }, root);
    svg("text", { x: x1(v), y: H - m.b + 18, class: "tick", "text-anchor": "middle" }, root).textContent = fmt(v, 2);
  }
  for (const v of ticksFor([-lim, lim], narrow ? 2 : 4)) {
    svg("line", { x1: x2(v), x2: x2(v), y1: m.t, y2: H - m.b, class: Math.abs(v) < 1e-9 ? "zero" : "grid" }, root);
    svg("text", { x: x2(v), y: H - m.b + 18, class: "tick", "text-anchor": "middle" }, root).textContent = `${v > 0 ? "+" : ""}${fmt(v, 2)}`;
  }
  svg("text", { x: m.l, y: 14, class: "axis-title" }, root).textContent = narrow ? "base ○ → E9 ●" : `${metricName(key)} · base ○ → E9 ●`;
  svg("text", { x: W - m.r, y: 14, class: "axis-title", "text-anchor": "end" }, root).textContent = narrow ? "diferencia" : "Diferencia pareada";
  rows.forEach((r, i) => {
    const cy = m.t + row * i + row / 2;
    const clear = clearOf(r);
    const g = svg("g", { class: `forest-row ${clear ? "clear" : ""}` }, root);
    svg("rect", { x: 0, y: cy - row / 2, width: W, height: row, class: "hit" }, g);
    svg("text", { x: m.l - 14, y: cy - 2, class: "row-label", "text-anchor": "end" }, g).textContent = label(r.model);
    svg("text", { x: m.l - 14, y: cy + 13, class: "row-sub", "text-anchor": "end" }, g).textContent = RECIPES[r.condition] ?? r.condition;
    svg("line", { x1: x1(r.from), x2: x1(r.to), y1: cy, y2: cy, class: "link" }, g);
    svg("circle", { cx: x1(r.from), cy, r: 4.5, class: "from" }, g);
    svg("circle", { cx: x1(r.to), cy, r: 4.5, class: "to" }, g);
    svg("line", { x1: x2(r.ci_low), x2: x2(r.ci_high), y1: cy, y2: cy, class: "ci" }, g);
    svg("rect", { x: x2(r.mean) - 5, y: cy - 5, width: 10, height: 10, class: "est", transform: `rotate(45 ${x2(r.mean)} ${cy})` }, g);
    svg("text", { x: W - m.r + 12, y: cy + 4, class: "row-value" }, g).textContent = signed(r.mean, 3);
    const html = `<b>${esc(label(r.model))} · ${esc(RECIPES[r.condition] ?? r.condition)}</b><span>${metricName(key)} en TEST, tres semillas</span><table>
      <tr><td>Línea base</td><td>${fmt(r.from)}</td></tr><tr><td>Variante E9</td><td>${fmt(r.to)}</td></tr>
      <tr><td>Diferencia</td><td>${signed(r.mean, 3)}</td></tr><tr><td>IC 95 %</td><td>${signed(r.ci_low, 3)} a ${signed(r.ci_high, 3)}</td></tr></table>`;
    g.addEventListener("mousemove", (e) => showTip(e, html));
    g.addEventListener("mouseleave", hideTip);
  });
  host.replaceChildren(root);
}

/* Curva por modelo según el número de normales de TRAIN, con el intervalo de cada punto. */
function drawScarcity() {
  const host = $("#scarcity");
  const key = state.scarcityMetric;
  const rows = (state.study.curve ?? []).filter((r) => r.metric === key);
  const models = [...new Set(rows.map((r) => r.model))].sort((a, b) => {
    const last = (n) => rows.find((r) => r.model === n && r.fraction === 1)?.mean ?? 0;
    return last(b) - last(a);
  });
  const fractions = [...new Set(rows.map((r) => r.fraction))].sort((a, b) => a - b);
  const W = width(host);
  const H = Math.round(Math.min(360, Math.max(280, W * 0.62)));
  const m = { t: 16, r: 112, b: 44, l: 48 };
  // La escala sigue a las medias: los intervalos de DRAEM-Ref, muy anchos, se recortan en el borde.
  const all = rows.map((r) => r.mean);
  const d = niceDomain(Math.min(...all), Math.max(...all), 0.25);
  if (d[1] > 1) d[1] = 1;
  const x = (f) => m.l + (fractions.indexOf(f) / (fractions.length - 1)) * (W - m.l - m.r);
  const y = (v) => H - m.b - ((Math.min(Math.max(v, d[0]), d[1]) - d[0]) / (d[1] - d[0])) * (H - m.t - m.b);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${metricName(key)} según las normales de entrenamiento` });
  for (const v of ticksFor(d, 5)) {
    svg("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), class: "grid" }, root);
    svg("text", { x: m.l - 8, y: y(v) + 4, class: "tick", "text-anchor": "end" }, root).textContent = fmt(v, 2);
  }
  for (const f of fractions) svg("text", { x: x(f), y: H - m.b + 18, class: "tick", "text-anchor": "middle" }, root).textContent = NORMALS[f] ?? f;
  svg("text", { x: W - m.r, y: H - 8, class: "axis-title", "text-anchor": "end" }, root).textContent = "normales en TRAIN →";
  // Etiquetas al final de cada línea, separadas para que no se monten.
  const ends = models.map((n) => ({ n, y: y(rows.find((r) => r.model === n && r.fraction === fractions.at(-1)).mean) })).sort((a, b) => a.y - b.y);
  ends.forEach((e, i) => (e.ly = Math.max(e.y, i ? ends[i - 1].ly + 15 : m.t)));
  const groups = {};
  models.forEach((name, i) => {
    const points = fractions.map((f) => rows.find((r) => r.model === name && r.fraction === f));
    const g = svg("g", { class: `series s${i}` }, root);
    groups[name] = g;
    svg("path", { d: points.map((p, j) => `${j ? "L" : "M"}${x(p.fraction)},${y(p.mean)}`).join(""), class: "line" }, g);
    for (const p of points) {
      svg("line", { x1: x(p.fraction), x2: x(p.fraction), y1: y(p.ci_low), y2: y(p.ci_high), class: "whisker" }, g);
      svg("circle", { cx: x(p.fraction), cy: y(p.mean), r: 3.5, class: "node" }, g);
    }
    const end = ends.find((e) => e.n === name);
    svg("text", { x: W - m.r + 12, y: end.ly + 4, class: "pt-label" }, g).textContent = label(name);
    const html = `<b>${esc(label(name))}</b><span>${metricName(key)} en TEST, media e IC 95 %</span><table>${points
      .map((p) => `<tr><td>${NORMALS[p.fraction]} normales</td><td>${fmt(p.mean)} <small>(${fmt(p.ci_low)}–${fmt(p.ci_high)})</small></td></tr>`)
      .join("")}</table>`;
    g.addEventListener("mousemove", (e) => {
      showTip(e, html);
      Object.entries(groups).forEach(([n, other]) => other.classList.toggle("dim", n !== name));
    });
    g.addEventListener("mouseleave", () => {
      hideTip();
      Object.values(groups).forEach((other) => other.classList.remove("dim"));
    });
  });
  host.replaceChildren(root);
  const h3 = (state.study.anova ?? []).find((r) => r.scale === "value" && r.source === "interaction");
  $("#scarcity-note").textContent = h3
    ? `H3 no se apoya: en el ANOVA del I-AUROC, la interacción entre arquitectura y fracción da F(${h3.df}, 32) = ${fmt(h3.f, 2)} y p = ${fmt(h3.p, 2)}. Con tres semillas la potencia es baja y DRAEM aporta casi toda la variación residual.`
    : "";
}

/* Diferencias pareadas de E5 y E4 en un mismo bosque, separadas por experimento. */
function drawDeltas() {
  const host = $("#deltas");
  const key = state.deltaMetric;
  const rows = [
    ...(state.study.flip_deltas ?? [])
      .filter((r) => r.metric === key && r.condition === "flip")
      .map((r) => ({ ...r, name: label(r.model), sub: "E5 · con reflexión", group: "E5" })),
    ...(state.study.synthetic ?? [])
      .filter((r) => r.metric === key)
      .map((r) => ({ ...r, name: SYNTHETIC[r.variant]?.[0] ?? r.variant, sub: SYNTHETIC[r.variant]?.[1] ?? "E4", group: "E4" })),
  ];
  const W = width(host);
  const row = 42;
  const narrow = W < 480;
  const m = { t: 22, r: 66, b: 34, l: narrow ? 146 : 196 };
  const H = m.t + m.b + row * rows.length + 12;
  const lim = Math.max(0.02, ...rows.flatMap((r) => [Math.abs(r.ci_low), Math.abs(r.ci_high)])) * 1.08;
  const x = (v) => m.l + ((v + lim) / (2 * lim)) * (W - m.l - m.r);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Diferencias pareadas de ${metricName(key)}` });
  for (const v of ticksFor([-lim, lim], 4)) {
    svg("line", { x1: x(v), x2: x(v), y1: m.t, y2: H - m.b, class: Math.abs(v) < 1e-9 ? "zero" : "grid" }, root);
    svg("text", { x: x(v), y: H - m.b + 18, class: "tick", "text-anchor": "middle" }, root).textContent = `${v > 0 ? "+" : ""}${fmt(v, 2)}`;
  }
  svg("text", { x: x(-lim), y: 12, class: "axis-title" }, root).textContent = narrow ? "←" : "← empeora";
  svg("text", { x: x(lim), y: 12, class: "axis-title", "text-anchor": "end" }, root).textContent = narrow ? "mejora →" : "mejora →";
  rows.forEach((r, i) => {
    const cy = m.t + row * i + row / 2 + (r.group === "E4" ? 12 : 0);
    if (i && r.group !== rows[i - 1].group) svg("line", { x1: 0, x2: W, y1: cy - row / 2 - 6, y2: cy - row / 2 - 6, class: "divider" }, root);
    const g = svg("g", { class: `forest-row ${clearOf(r) ? "clear" : ""}` }, root);
    svg("rect", { x: 0, y: cy - row / 2, width: W, height: row, class: "hit" }, g);
    svg("text", { x: m.l - 14, y: cy - 2, class: "row-label", "text-anchor": "end" }, g).textContent = r.name;
    svg("text", { x: m.l - 14, y: cy + 13, class: "row-sub", "text-anchor": "end" }, g).textContent = r.sub;
    svg("line", { x1: x(r.ci_low), x2: x(r.ci_high), y1: cy, y2: cy, class: "ci" }, g);
    svg("rect", { x: x(r.mean) - 5, y: cy - 5, width: 10, height: 10, class: "est", transform: `rotate(45 ${x(r.mean)} ${cy})` }, g);
    svg("text", { x: W - m.r + 12, y: cy + 4, class: "row-value" }, g).textContent = signed(r.mean, 3);
    const html = `<b>${esc(r.name)}</b><span>${esc(r.sub)} · ${metricName(key)}</span><table>
      <tr><td>Diferencia</td><td>${signed(r.mean, 3)}</td></tr><tr><td>IC 95 %</td><td>${signed(r.ci_low, 3)} a ${signed(r.ci_high, 3)}</td></tr>
      <tr><td>Semillas</td><td>${r.count}</td></tr></table>`;
    g.addEventListener("mousemove", (e) => showTip(e, html));
    g.addEventListener("mouseleave", hideTip);
  });
  host.replaceChildren(root);
}

/* ---------- Arranque ---------- */

async function loadModels() {
  const response = await fetch("/api/models");
  const info = await response.json();
  state.models = info.models;
  state.byName = Object.fromEntries(info.models.map((m) => [m.name, m]));
  state.prob = info.pixel_probability;
  state.frac = info.mask_fraction;
  setProb(state.prob);
  setFrac(state.frac);
  const ready = info.models.filter((m) => m.ready).length;
  const status = $("#status");
  status.classList.toggle("ok", ready === info.models.length);
  status.classList.toggle("warn", ready !== info.models.length);
  $("#status-text").textContent = `${ready}/${info.models.length} listos · ${info.device.toUpperCase()}`;
  status.title = info.models
    .filter((m) => !m.ready)
    .map((m) => `${m.label}: ${m.error}`)
    .join("\n");
}

async function loadStudy(request = fetch("/api/study")) {
  const response = await request;
  if (!response.ok) throw new Error("Sin datos del estudio");
  state.study = await response.json();
  state.summary = buildSummary(state.study);
  $("#foot-hash").textContent = `conjunto ${state.study.dataset_hash.slice(0, 12)}`;
  const select = $("#metric-select");
  const groups = {};
  for (const [key, meta] of Object.entries(METRICS)) if (modelOrder().some((n) => summaryOf(n)[key])) (groups[meta.group] ??= []).push([key, meta]);
  select.innerHTML = Object.entries(groups)
    .map(([g, items]) => `<optgroup label="${g}">${items.map(([k, m]) => `<option value="${k}" ${k === state.metric ? "selected" : ""}>${m.name}</option>`).join("")}</optgroup>`)
    .join("");
  select.addEventListener("change", () => {
    state.metric = select.value;
    drawDots();
  });
  placeholders();
  drawKpis();
  drawResultsTable();
  drawCostTable();
  drawCharts();
  drawDates();
  drawWindows();
  drawGainKpis();
}

let resizeTimer;
let lastWidth = window.innerWidth;
window.addEventListener("resize", () => {
  if (window.innerWidth === lastWidth || !state.summary) return;
  lastWidth = window.innerWidth;
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(drawCharts, 120);
});

route();
syncLayerControls();
// Modelos y estudio se piden a la vez: cada viaje al servidor cuesta lo mismo que la latencia de la red.
const studyRequest = fetch("/api/study");
loadModels()
  .then(() => loadStudy(studyRequest))
  .catch((error) => {
    $("#status").classList.add("warn");
    $("#status-text").textContent = "API no disponible";
    console.error(error);
  });
