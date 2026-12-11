// BirdLab page logic. History lives in this page's memory only: nothing is written to browser storage.
"use strict";

const $ = (id) => document.getElementById(id);
const form = $("controls");
const state = { config: null, byLabel: new Map(), byId: new Map(), runs: [], job: null, timer: null, current: null, pinned: null, started: 0, enlarging: new Set() };

async function api(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (e) {
    throw new Error("Could not reach the birdlab app. Is it still running in the terminal?");
  }
  let body = null;
  try { body = await response.json(); } catch (e) { /* not JSON */ }
  if (!response.ok) {
    const detail = body && body.detail;
    throw new Error(typeof detail === "string" ? detail : Array.isArray(detail)
      ? "One of the settings is out of range. Check the controls and try again." : `The app answered with an error (${response.status}).`);
  }
  return body;
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

// ---- setup -------------------------------------------------------------------------------------------------------

async function loadConfig() {
  let config;
  try {
    config = await api("/api/config");
  } catch (e) {
    $("status-text").textContent = "The model is not available.";
    showError(e.message);
    return;
  }
  if (!config.ready) {
    $("status-text").textContent = "Loading the model. This takes about half a minute after the app starts…";
    setTimeout(loadConfig, 2000);
    return;
  }
  state.config = config;
  for (const g of config.genera) {
    state.byLabel.set(g.label.toLowerCase(), g);
    state.byId.set(g.id, g);
  }
  combo("genus"); combo("second");
  const limits = config.limits;
  setRange($("count"), limits.count, Math.min(2, limits.count[1]));
  setRange($("guidance"), limits.guidance);
  setRange($("slope"), limits.start_noise);
  setRange($("switch"), limits.switch_at);
  $("dev-banner").hidden = config.adapter !== "dev";
  $("history-note").textContent = "Runs from this visit appear here. Reloading the page clears the list" +
    (config.saved ? (config.folder ? `; the pictures stay in ${config.folder}.` : "; the pictures stay in the output folder.")
      : "; nothing is saved.");
  $("seed").value = Math.floor(Math.random() * 100000);
  setBird("genus", "Athene");
  setBird("second", "Merops");
  syncOutputs();
  $("generate").disabled = false;
  $("status-text").textContent = "";
}

// Bird picker: typing narrows the list; the arrow (or the Down key) always opens the whole list.
function combo(id) {
  const input = $(id), box = input.parentElement, list = box.querySelector("ul"), arrow = box.querySelector("button");
  let shown = [], active = -1;
  const show = document.createElement("span");
  show.className = "combo-show"; show.setAttribute("aria-hidden", "true");
  box.append(show);
  const isOpen = () => !list.hidden;

  function mark(i, scroll) {
    active = i;
    [...list.children].forEach((li, k) => li.classList.toggle("active", k === i));
    if (i >= 0) {
      input.setAttribute("aria-activedescendant", list.children[i].id);
      if (scroll) list.children[i].scrollIntoView({ block: "nearest" });
    } else input.removeAttribute("aria-activedescendant");
  }

  function open(all) {
    const text = all ? "" : input.value.trim().toLowerCase(), current = chosen(id);
    shown = state.config.genera.filter((g) => g.label.toLowerCase().includes(text));
    list.textContent = "";
    shown.forEach((g, i) => {
      const li = document.createElement("li");
      li.id = `${id}-option-${i}`; li.setAttribute("role", "option"); li.append(styled(g.label));
      li.setAttribute("aria-selected", String(g === current));
      li.addEventListener("click", () => pick(g));
      list.append(li);
    });
    if (!shown.length) {
      const li = document.createElement("li");
      li.className = "none"; li.textContent = "No bird matches."; list.append(li);
    }
    list.hidden = false;
    input.setAttribute("aria-expanded", "true");
    const at = shown.indexOf(current);
    mark(at, false);
    if (at >= 0) list.scrollTop = list.children[at].offsetTop - list.clientHeight / 2 + 20; else list.scrollTop = 0;
  }

  function close() {
    list.hidden = true; active = -1;
    input.setAttribute("aria-expanded", "false"); input.removeAttribute("aria-activedescendant");
  }

  function pick(g) {
    input.value = g.label;
    close(); showBird(id); input.focus();
  }

  input.addEventListener("input", () => open(false));
  arrow.addEventListener("click", () => { if (isOpen()) close(); else open(true); input.focus(); });
  list.addEventListener("mousedown", (e) => e.preventDefault());       // keep the focus in the text box
  input.addEventListener("blur", () => setTimeout(() => { if (!box.contains(document.activeElement)) close(); }, 0));
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!isOpen()) { open(true); return; }
      if (shown.length) mark((active + (e.key === "ArrowDown" ? 1 : shown.length - 1) + (active < 0 && e.key === "ArrowUp" ? 1 : 0)) % shown.length, true);
    } else if (e.key === "Enter" && isOpen()) {
      e.preventDefault();                                              // choose the bird; do not start a run
      if (active >= 0) pick(shown[active]); else close();
    } else if (e.key === "Escape" && isOpen()) {
      e.preventDefault(); close();
    }
  });
}

function setRange(input, [min, max], value) {
  input.min = min; input.max = max;
  if (value !== undefined) input.value = value;
}

// "Bee eaters (g. Merops)" with the bracket in italics, as scientific names are set.
function styled(label) {
  const at = label.indexOf(" (g. "), piece = document.createDocumentFragment();
  if (at < 0) { piece.append(label); return piece; }
  const genus = document.createElement("i");
  genus.textContent = label.slice(at + 1);
  piece.append(label.slice(0, at + 1), genus);
  return piece;
}

function styledRun(s) {
  const piece = styled(s.label);
  if (s.second) piece.append(", then ", styled(s.second_label), ` after ${s.switch_at}%`);
  return piece;
}

function setBird(field, id) {
  const g = state.byId.get(id);
  if (g) { $(field).value = g.label; showBird(field); }
}

function chosen(field) {
  return state.byLabel.get($(field).value.trim().toLowerCase()) || null;
}

function showBird(field) {
  $("switch-out").textContent = leanText();      // the lean names the birds, so it follows the pickers
  const g = chosen(field), box = $(field).closest(".bird"), figure = box.querySelector(".preview");
  const shown = box.querySelector(".combo-show");        // the chosen name over the text box, so its bracket can be italic
  if (shown) { shown.textContent = ""; if (g) shown.append(styled(g.label)); shown.parentElement.classList.toggle("has-bird", Boolean(g)); }
  box.querySelector(".hint").hidden = Boolean(g) || !$(field).value.trim();
  if (!g || !g.credit) { figure.hidden = true; return; }
  const img = figure.querySelector("img"), c = g.credit;
  img.src = `/api/genera/${encodeURIComponent(g.id)}/preview`;
  img.alt = `A real ${c.species}, for reference.`;
  const caption = figure.querySelector("figcaption");
  caption.textContent = "";
  const species = document.createElement("i"); species.textContent = c.species;
  if (typeof c.url === "string" && /^https?:\/\//i.test(c.url)) {
    const link = document.createElement("a"); link.href = c.url; link.textContent = "iNaturalist"; link.rel = "noopener"; link.target = "_blank";
    caption.append(species, ` · photo by ${c.observer} · ${c.licence} · `, link);
  } else {
    caption.append(species, ` · photo by ${c.observer} · ${c.licence} · iNaturalist`);
  }
  figure.hidden = false;
}

function noiseValue() {
  return Number($("slope").value);
}

// Noise colours by spectral exponent n, where power goes as 1/f^n.
function noiseName(v) {
  const names = [[-2, "violet"], [-1, "blue"], [0, "white"], [1, "pink"], [2, "brown"]];
  const exact = names.find(([n]) => n === v);
  if (exact) return exact[1];
  const [lo, hi] = [names.filter(([n]) => n < v).pop(), names.find(([n]) => n > v)];
  return `between ${lo[1]} and ${hi[1]}`;
}

function noiseNumber(v) {
  return (v > 0 ? "+" : "") + String(Number(v.toFixed(2))).replace("-", "−");
}

// Number of birds: a number beside Generate with up and down arrows. Typing a number works too.
function birdCount() {
  const input = $("count");
  return Math.max(Number(input.min), Math.min(Number(input.max), Math.round(Number(input.value)) || Number(input.min)));
}

function stepCount(by) {
  const input = $("count"), now = Number(input.value) || Number(input.min);
  input.value = Math.max(Number(input.min), Math.min(Number(input.max), now + by));
  input.dispatchEvent(new Event("input", { bubbles: true }));
}
$("count-up").addEventListener("click", () => stepCount(1));
$("count-down").addEventListener("click", () => stepCount(-1));
$("count").addEventListener("change", () => stepCount(0));       // bring a typed number back into range

// Hybrid: Swap exchanges which bird starts and which takes over. Mirror also flips the switch point (60% becomes 40%).
// Hybrid mix: the slider holds the share of steps given to the second bird (the model is told "switch after 100 − that").
// Left of the middle leans to the first bird, right to the second.
function leanText() {
  const share = Number($("switch").value);
  if (share === 50) return "even";
  const bird = chosen(share < 50 ? "genus" : "second");
  return `leans ${bird ? bird.id : share < 50 ? "first" : "second"} ${Math.max(share, 100 - share)}%`;
}

function swapBirds() {
  const first = $("genus"), second = $("second");
  [first.value, second.value] = [second.value, first.value];
  showBird("genus"); showBird("second");
  $("switch-out").textContent = leanText();
}
$("swap").addEventListener("click", swapBirds);
$("mirror").addEventListener("click", () => {
  swapBirds();
  const at = $("switch");
  at.value = 100 - Number(at.value);
  at.dispatchEvent(new Event("input", { bubbles: true }));
});

// Ticking Random puts a fresh seed in the box; unticking keeps the number that is there.
$("random-seed").addEventListener("click", (e) => { if (e.target.checked) $("seed").value = Math.floor(Math.random() * 100000); });

// Starting noise: the slider and the number box show the same value; either can set it.
function setSlope(value) {
  const slider = $("slope");
  slider.value = Math.max(Number(slider.min), Math.min(Number(slider.max), value));
  slider.dispatchEvent(new Event("input", { bubbles: true }));
}
$("slope-up").addEventListener("click", () => setSlope(noiseValue() + 0.05));
$("slope-down").addEventListener("click", () => setSlope(noiseValue() - 0.05));
$("slope-box").addEventListener("input", (e) => { if (e.target.value !== "" && !Number.isNaN(Number(e.target.value))) setSlope(Number(e.target.value)); });
$("slope-box").addEventListener("change", (e) => { e.target.value = Number(noiseValue().toFixed(2)); });   // tidy what was typed

function syncOutputs() {
  $("guidance-out").textContent = Number($("guidance").value).toFixed(1);
  if (document.activeElement !== $("slope-box")) $("slope-box").value = Number(noiseValue().toFixed(2));
  $("switch-out").textContent = leanText();
  const mode = form.elements.mode.value, two = mode === "two", any = mode === "none", monster = mode === "monster";
  $("birds").hidden = any || monster; $("any-note").hidden = !any; $("monster-note").hidden = !monster;
  $("guidance-field").hidden = any || monster;
  $("bird-second").hidden = !two;
  $("genus-label").textContent = two ? "Start with…" : "Bird";
  $("switch-field").hidden = !two;
  $("advanced").hidden = monster;
  $("seed").disabled = $("random-seed").checked;
}

form.addEventListener("input", (e) => {
  if (e.target.id === "genus" || e.target.id === "second") showBird(e.target.id);
  syncOutputs();
});

// ---- running -----------------------------------------------------------------------------------------------------

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (state.job || !state.config) return;
  showError("");
  const mode = form.elements.mode.value, two = mode === "two", any = mode === "none", monster = mode === "monster";
  const first = any || monster ? null : chosen("genus"), second = two ? chosen("second") : null;
  if (!any && !monster && (!first || (two && !second))) {
    showBird("genus"); if (two) showBird("second");
    $(first ? "second-hint" : "genus-hint").hidden = false;
    $(first ? "second" : "genus").focus();
    showError("Choose a bird from the list before generating.");
    return;
  }
  const seedField = $("seed"), randomSeed = $("random-seed").checked;
  if (!monster && !randomSeed && !(seedField.value !== "" && Number.isInteger(Number(seedField.value)) && Number(seedField.value) >= 0 && Number(seedField.value) <= 2147483647)) {
    $("advanced").open = true;
    seedField.focus();
    showError("The seed must be a whole number from 0 to 2147483647.");
    return;
  }
  if (randomSeed && !monster) seedField.value = Math.floor(Math.random() * 100000);   // rolled here, so the box shows the seed in use
  const body = monster ? monstrosity() : { genus: first ? first.id : null, second: second ? second.id : null, switch_at: 100 - Number($("switch").value),
    guidance: Number($("guidance").value), start_noise: noiseValue(), seed: Number(seedField.value),
    count: birdCount(), enlarge: false };
  setBusy(true, "Sending…");
  try {
    const job = await api("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    state.job = { id: job.id, shown: 0, run: null, misses: 0 };
    state.started = Date.now();
    update(job);
    state.timer = setInterval(poll, 700);
  } catch (err) {
    setBusy(false, "Not started. Your settings are unchanged.");
    showError(err.message);
  }
});

// Monstrosity: every model setting at random over its whole range. The number of birds stays as set.
// Monstrosity keeps the noise where birds still form: up to +0.3 at low guidance, up to +1 once guidance is 4 or more.
const monsterNoise = (guidance) => [-1, guidance >= 4 ? 1 : 0.3];

function monstrosity() {
  const limits = state.config.limits;
  let birds = state.config.genera.filter((g) => g.credit);
  if (birds.length < 2) birds = state.config.genera.filter((g) => g.id !== "other");
  if (!birds.length) birds = state.config.genera;
  const between = ([min, max], step) => Number((Math.round((min + Math.random() * (max - min)) / step) * step).toFixed(2));
  const first = birds[Math.floor(Math.random() * birds.length)];
  let second = first;
  if (birds.length > 1) while (second === first) second = birds[Math.floor(Math.random() * birds.length)];
  const guidance = between(limits.guidance, 0.1);
  return { genus: first.id, second: second.id, switch_at: between(limits.switch_at, 5), guidance,
    start_noise: between(monsterNoise(guidance), 0.05), seed: Math.floor(Math.random() * 100000),
    count: birdCount(), enlarge: false };
}

$("cancel").addEventListener("click", async () => {
  if (!state.job) return;
  const j = state.job;
  j.cancelling = true;
  $("cancel").disabled = true;
  $("status-text").textContent = "Cancelling…";
  try {
    await api(`/api/jobs/${j.id}/cancel`, { method: "POST" });
  } catch (err) {
    j.cancelling = false;
    if (state.job === j) $("cancel").disabled = false;
    showError(err.message);
  }
});

async function poll() {
  if (!state.job || state.job.polling) return;
  const id = state.job.id;
  state.job.polling = true;
  try {
    const job = await api(`/api/jobs/${id}`);
    if (state.job && state.job.id === id) { state.job.misses = 0; update(job); }
  } catch (err) {
    if (state.job && state.job.id === id && ++state.job.misses >= 4) {   // the server stopped answering: give up, keep the settings
      stop(`Stopped. ${state.job.shown ? "The birds already drawn are kept below. " : ""}Your settings are unchanged.`);
      showError(err.message);
    }
  } finally {
    if (state.job && state.job.id === id) state.job.polling = false;
  }
}

function clock() {
  const s = Math.round((Date.now() - state.started) / 1000);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function update(job) {
  const j = state.job, n = job.settings.count, bar = $("progress");
  if (job.images.length > j.shown) {             // a batch finished: add its birds to the session and show the newest
    if (!j.run) { j.run = { id: job.id, settings: job.settings, images: [], status: job.status }; state.runs.unshift(j.run); }
    j.run.images = job.images;
    j.shown = job.images.length;
    if (!state.current || state.current.run !== j.run) state.current = { run: j.run, index: 0 };
    renderRuns(); renderStage();
  }
  if (j.run) {
    const large = j.run.images.some((im) => im.large) !== job.images.some((im) => im.large);
    j.run.images = job.images; j.run.status = job.status;
    if (large) { renderRuns(); renderStage(); }
  }
  if (j.cancelling && (job.status === "queued" || job.status === "running" || job.status === "enlarging")) {
    $("status-text").textContent = "Cancelling…";
  } else if (job.status === "queued") {
    bar.hidden = true;
    $("status-text").textContent = job.ahead ? `Waiting: ${job.ahead} run${job.ahead > 1 ? "s" : ""} ahead of yours.` : "Waiting to start…";
  } else if (job.status === "running") {
    bar.hidden = false; bar.value = job.progress;
    $("status-text").textContent = `Drawing ${n} bird${n > 1 ? "s" : ""}: ${Math.round(job.progress * 100)}% · ${clock()}`;
  } else if (job.status === "enlarging") {
    bar.hidden = false; bar.removeAttribute("value");
    $("status-text").textContent = `Enlarging to 2048 px… ${clock()}`;
  } else if (job.status === "done") {
    stop(`Done: ${n} bird${n > 1 ? "s" : ""} in ${Math.round(job.seconds)} s, seed ${job.settings.seed}.`);
    if (j.run) { renderRuns(); renderStage(); }
  } else if (job.status === "cancelled") {
    stop(`Cancelled. ${job.images.length ? `${job.images.length} of ${n} birds were finished and are kept below.` : "Nothing was drawn."}`);
    if (j.run) renderRuns();
  } else if (job.status === "failed") {
    stop("The run failed. Your settings are unchanged.");
    showError(job.error || "The model failed while drawing.");
    if (j.run) renderRuns();
  }
}

function stop(message) {
  clearInterval(state.timer);
  state.timer = null; state.job = null;
  setBusy(false, message);
}

function setBusy(busy, message) {
  $("generate").disabled = busy;
  $("generate").textContent = busy ? "Generating…" : "Generate";
  $("cancel").hidden = !busy; $("cancel").disabled = false;
  if (!busy) { $("progress").hidden = true; $("progress").value = 0; }
  $("status-text").textContent = message;
}

// ---- results -----------------------------------------------------------------------------------------------------

function describeRun(s) {
  return s.second ? `${s.label}, then ${s.second_label} after ${s.switch_at}%` : s.label;
}

function noiseText(v) {
  return `${noiseNumber(v)} (${noiseName(v)})`;
}

function same(a, b) {
  return a && b && a.run === b.run && a.index === b.index;
}

function resultCard(pick, tagText) {
  const { run, index } = pick, s = run.settings, image = run.images[index];
  const card = document.getElementById("result-template").content.firstElementChild.cloneNode(true);
  const img = card.querySelector("img"), title = card.querySelector(".title");
  img.src = image.url;
  img.alt = `Generated bird: ${describeRun(s)}, seed ${s.seed}, bird ${index + 1} of ${s.count}.`;
  img.addEventListener("error", () => {
    const gone = document.createElement("p");
    gone.className = "gone";
    gone.textContent = "This picture is from an earlier start of the app. Use its settings to draw it again.";
    img.replaceWith(gone);
    card.querySelectorAll(".download, .download-large, .make-large").forEach((a) => { a.hidden = true; });
  });
  if (tagText) { const tag = document.createElement("span"); tag.className = "tag"; tag.textContent = tagText; title.append(tag); }
  title.append(styledRun(s));
  const rows = [["Seed", s.seed], ["Bird", `${index + 1} of ${s.count}`], ["Guidance", s.guidance === null ? "none (no label)" : s.guidance.toFixed(1)],
    ["Starting noise", noiseText(s.start_noise)], ["Sampler", `${s.sampler}, ${s.steps} steps`], ["Size", `${s.size} px${image.large ? " and 2048 px" : ""}`]];
  if (s.second) rows.splice(2, 0, ["Switch", `after ${s.switch_at}% of the steps`]);
  const list = card.querySelector(".settings");
  for (const [k, v] of rows) {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = k; dd.textContent = v; list.append(dt, dd);
  }
  card.querySelector(".download").href = `${image.url}?download=1`;
  const large = card.querySelector(".download-large");
  const make = card.querySelector(".make-large"), key = `${run.id}:${index}`;
  if (image.large) { large.hidden = false; large.href = `${image.large}&download=1`; }
  else if (state.config.enlarge) {
    make.hidden = false;
    if (state.enlarging.has(key)) { make.disabled = true; make.textContent = state.job ? "Enlarging after this run…" : "Enlarging…"; }
    make.addEventListener("click", () => enlarge(run, index, key));
  }
  card.querySelector(".reuse").addEventListener("click", () => reuse(s));
  const pin = card.querySelector(".pin"), isPinned = same(state.pinned, pick);
  pin.textContent = isPinned ? "Stop comparing" : "Keep to compare";
  pin.addEventListener("click", () => {
    state.pinned = isPinned ? null : pick;
    renderRuns(); renderStage();
  });
  return card;
}

// A 2048 px copy of a picture that was drawn without one. It waits behind a run in progress.
async function enlarge(run, index, key) {
  state.enlarging.add(key);
  showError("");
  renderStage();
  try {
    const answer = await api(`/api/jobs/${run.id}/images/${index}/enlarge`, { method: "POST" });
    run.images[index].large = answer.large;
  } catch (err) {
    showError(err.message);
  }
  state.enlarging.delete(key);
  renderStage();
}

function renderStage() {
  const stage = $("stage");
  stage.textContent = "";
  if (!state.current) { stage.append($("empty") || emptyNote()); stage.className = "stage"; return; }
  const comparing = state.pinned && !same(state.pinned, state.current);
  stage.className = comparing ? "stage compare" : "stage";
  if (comparing) stage.append(resultCard(state.pinned, "Kept"));
  stage.append(resultCard(state.current, comparing ? "Now" : same(state.pinned, state.current) ? "Kept" : ""));
}

function emptyNote() {
  const p = document.createElement("p");
  p.className = "empty"; p.id = "empty";
  p.textContent = "Nothing drawn yet. Choose a bird and press Generate.";
  return p;
}

function renderRuns() {
  const list = $("runs");
  list.textContent = "";
  state.runs.forEach((run, r) => {
    const s = run.settings, item = document.createElement("li"), text = document.createElement("div"), thumbs = document.createElement("div");
    item.className = "run"; thumbs.className = "thumbs";
    const what = document.createElement("p"), meta = document.createElement("p");
    what.className = "what"; what.append(styledRun(s));
    const partial = run.status === "cancelled" || run.status === "failed" ? ` · ${run.status} after ${run.images.length} of ${s.count}` : "";
    meta.textContent = `seed ${s.seed}${s.guidance === null ? "" : ` · guidance ${s.guidance.toFixed(1)}`} · noise ${noiseText(s.start_noise)}${partial}`;
    text.append(what, meta);
    run.images.forEach((image, index) => {
      const pick = { run, index }, b = document.createElement("button"), img = document.createElement("img");
      b.type = "button"; b.className = "thumb" + (same(state.pinned, pick) ? " pinned" : "");
      b.setAttribute("aria-pressed", String(same(state.current, pick)));
      b.setAttribute("aria-label", `Show ${describeRun(s)}, seed ${s.seed}, bird ${index + 1} of ${s.count}` + (same(state.pinned, pick) ? " (kept for comparison)" : ""));
      img.src = image.url; img.alt = ""; img.width = 104; img.height = 104; img.loading = "lazy";
      b.append(img);
      b.addEventListener("click", () => { state.current = pick; renderRuns(); renderStage(); $("viewer-title").scrollIntoView({ block: "nearest" }); });
      thumbs.append(b);
    });
    item.append(text, thumbs);
    list.append(item);
  });
}

function reuse(s) {
  form.elements.mode.value = s.genus === null ? "none" : s.second ? "two" : "one";
  if (s.genus !== null) setBird("genus", s.genus);
  if (s.second) { setBird("second", s.second); $("switch").value = 100 - s.switch_at; }
  if (s.guidance !== null) $("guidance").value = s.guidance;
  $("slope").value = s.start_noise;
  $("random-seed").checked = false;
  $("seed").value = s.seed;
  $("advanced").open = true;                 // the seed and noise just loaded are in there
  $("count").value = Math.min(s.count, Number($("count").max));
  syncOutputs();
  $("status-text").textContent = `Settings loaded from seed ${s.seed}. Press Generate to draw the same birds again.`;
  $("generate").focus();
}

loadConfig();
