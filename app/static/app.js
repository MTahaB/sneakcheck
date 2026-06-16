"use strict";

const MAX_FILES = 8;
const ARC_LEN = 270.2;           // length of the semicircle gauge arc
const state = { files: [] };

const $ = (id) => document.getElementById(id);
const dropzone = $("dropzone");
const fileInput = $("file-input");
const thumbs = $("thumbs");
const analyzeBtn = $("analyze-btn");
const clearBtn = $("clear-btn");
const explainToggle = $("explain-toggle");
const resultCard = $("result-card");
const loader = $("loader");
const loaderText = $("loader-text");
const toast = $("toast");
const banner = $("model-banner");
const investigateBtn = $("investigate-btn");
const agentReport = $("agent-report");

const MODEL_NAMES = {
  jordan1: "Air Jordan 1", jordan3: "Air Jordan 3", jordan4: "Air Jordan 4",
  jordan11: "Air Jordan 11", dunk: "Dunk", dunk_sb: "Dunk SB",
  airmax90: "Air Max 90", airmax95: "Air Max 95", airmax97: "Air Max 97",
  airmax1: "Air Max 1", airmax: "Air Max", airforce1: "Air Force 1",
  vapormax: "VaporMax", blazer: "Blazer", unknown: "Unknown model",
};

// ---------------------------------------------------------------- effects

// scroll reveal
const io = new IntersectionObserver((entries) => {
  entries.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } });
}, { threshold: 0.12 });
document.querySelectorAll(".reveal").forEach((el) => io.observe(el));

// 3D tilt on cards
document.querySelectorAll(".tilt").forEach((card) => {
  card.addEventListener("pointermove", (e) => {
    const r = card.getBoundingClientRect();
    const px = (e.clientX - r.left) / r.width - 0.5;
    const py = (e.clientY - r.top) / r.height - 0.5;
    card.style.transform =
      `perspective(900px) rotateY(${px * 7}deg) rotateX(${-py * 7}deg) translateZ(6px)`;
  });
  card.addEventListener("pointerleave", () => { card.style.transform = ""; });
});

// animated count-up for the gauge number
function animateNumber(el, to, suffix = "%") {
  const dur = 900, t0 = performance.now();
  function step(now) {
    const k = Math.min(1, (now - t0) / dur);
    const eased = 1 - Math.pow(1 - k, 3);
    el.textContent = `${Math.round(to * eased)}${suffix}`;
    if (k < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

// ---------------------------------------------------------------- upload

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});
fileInput.addEventListener("change", () => addFiles([...fileInput.files]));

["dragenter", "dragover"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.add("dragover"); }));
["dragleave", "drop"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.remove("dragover"); }));
dropzone.addEventListener("drop", (e) =>
  addFiles([...e.dataTransfer.files].filter((f) => f.type.startsWith("image/"))));

clearBtn.addEventListener("click", () => {
  state.files = [];
  renderThumbs();
  resultCard.classList.add("hidden");
});

function addFiles(files) {
  for (const file of files) {
    if (state.files.length >= MAX_FILES) { showToast(`Maximum ${MAX_FILES} photos.`); break; }
    state.files.push(file);
  }
  fileInput.value = "";
  renderThumbs();
}

function renderThumbs() {
  thumbs.innerHTML = "";
  state.files.forEach((file, idx) => {
    const div = document.createElement("div");
    div.className = "thumb";
    const img = document.createElement("img");
    img.src = URL.createObjectURL(file);
    img.onload = () => URL.revokeObjectURL(img.src);
    const btn = document.createElement("button");
    btn.textContent = "✕";
    btn.title = "Remove";
    btn.onclick = () => { state.files.splice(idx, 1); renderThumbs(); };
    div.append(img, btn);
    thumbs.append(div);
  });
  const has = state.files.length > 0;
  analyzeBtn.disabled = !has;
  clearBtn.classList.toggle("hidden", !has);
}

// ---------------------------------------------------------------- analyze

analyzeBtn.addEventListener("click", async () => {
  const form = new FormData();
  state.files.forEach((f) => form.append("files", f, f.name));
  form.append("explain", explainToggle.checked ? "true" : "false");

  loaderText.textContent = explainToggle.checked
    ? "Analyzing & computing heatmaps…" : "Analyzing…";
  loader.classList.remove("hidden");
  resultCard.classList.add("hidden");
  try {
    const resp = await fetch("/api/predict", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `Error ${resp.status}`);
    renderResult(data);
  } catch (err) {
    showToast(err.message);
  } finally {
    loader.classList.add("hidden");
  }
});

function renderResult(data) {
  resultCard.classList.remove("hidden");
  agentReport.classList.add("hidden");      // reset agent panel for the new analysis
  agentReport.innerHTML = "";
  const p = data.fake_probability;

  const arc = $("gauge-arc");
  // reset then animate the arc fill
  arc.style.strokeDashoffset = String(ARC_LEN);
  requestAnimationFrame(() => { arc.style.strokeDashoffset = String(ARC_LEN * (1 - p)); });
  animateNumber($("gauge-value"), p * 100);

  const label = $("verdict-label");
  label.textContent = data.verdict_label;
  label.className = `verdict-label ${data.verdict}`;
  $("confidence").textContent =
    `Verdict confidence: ${Math.round(data.confidence * 100)}% · ${data.n_images} photo(s) analyzed`;

  const modelTop = $("model-top");
  modelTop.innerHTML = "";
  if (data.model_top && data.model_top.length) {
    const title = document.createElement("div");
    title.className = "hint";
    title.textContent = "Identified model:";
    modelTop.append(title);
    data.model_top.forEach(({ model, probability }) => {
      const row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML =
        `<span class="name">${MODEL_NAMES[model] || model}</span>` +
        `<span class="bar"><i style="width:0%"></i></span>` +
        `<span class="pct">${Math.round(probability * 100)}%</span>`;
      modelTop.append(row);
      requestAnimationFrame(() =>
        { row.querySelector("i").style.width = `${Math.round(probability * 100)}%`; });
    });
  }

  const perImage = $("per-image");
  perImage.innerHTML = "";
  data.per_image.forEach((item, idx) => {
    const card = document.createElement("div");
    card.className = "pi-card";
    const src = item.heatmap || URL.createObjectURL(state.files[idx]);
    const prob = item.fake_probability;
    const cls = prob < 0.35 ? "low" : prob > 0.65 ? "high" : "mid";
    card.innerHTML =
      `<img src="${src}" alt="${item.filename}">` +
      `<div class="pi-meta"><span class="score ${cls}">p(fake) = ${(prob * 100).toFixed(1)}%</span>` +
      `<br>${item.filename}${item.heatmap ? " · Grad-CAM" : ""}</div>`;
    perImage.append(card);
  });

  $("disclaimer").textContent = data.disclaimer || "";
  resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------------------------------------------------------------- misc

function showToast(message) {
  toast.textContent = message;
  toast.classList.remove("hidden");
  setTimeout(() => toast.classList.add("hidden"), 5000);
}

// ---------------------------------------------------------------- agent

const AGENT_COLORS = {
  likely_authentic: "authentic", uncertain: "uncertain", likely_counterfeit: "counterfeit",
};
const CHECK_MARK = { consistent: "✓", suspicious: "✗", inconclusive: "?" };
const OFFICIAL = {
  official: { cls: "authentic", txt: "✅ official Nike release" },
  not_official: { cls: "counterfeit", txt: "🔴 not an official Nike colorway" },
  unverified: { cls: "uncertain", txt: "🟡 could not verify (maybe brand-new)" },
  unknown: { cls: "uncertain", txt: "—" },
};

investigateBtn.addEventListener("click", async () => {
  if (!state.files.length) { showToast("Upload photos and analyze first."); return; }
  const form = new FormData();
  state.files.forEach((f) => form.append("files", f, f.name));
  loaderText.textContent = "Agent investigating — checking model-specific points… (~20–30s)";
  loader.classList.remove("hidden");
  try {
    const resp = await fetch("/api/authenticate", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `Error ${resp.status}`);
    renderAgentReport(data);
  } catch (err) {
    showToast(err.message);
  } finally {
    loader.classList.add("hidden");
  }
});

function renderAgentReport(d) {
  const cls = AGENT_COLORS[d.verdict] || "uncertain";
  const checks = (d.checks || []).map((c) => {
    const mk = CHECK_MARK[c.status] || "·";
    return `<li class="chk ${c.status || ""}"><span class="mk">${mk}</span>` +
           `<span class="ck-aspect">${c.aspect || ""}</span>` +
           `<span class="ck-find">${c.finding || ""}</span></li>`;
  }).join("");
  const trace = (d.trace || []).map((t) => `<li>${t}</li>`).join("");
  const off = OFFICIAL[d.colorway_official] || null;
  const colorwayLine = d.colorway
    ? `<div class="agent-colorway ${off ? off.cls : ""}">` +
        `<strong>${d.colorway}</strong> — ${off ? off.txt : (d.colorway_official || "")}</div>`
    : "";
  agentReport.innerHTML =
    `<div class="agent-head">` +
      `<span class="agent-badge ${cls}">${d.verdict_label || d.verdict}</span>` +
      `<span class="agent-conf">confidence ${Math.round((d.confidence || 0) * 100)}%` +
      `${d.model ? " · " + d.model : ""}</span>` +
    `</div>` +
    colorwayLine +
    (checks ? `<ul class="checks">${checks}</ul>` : "") +
    `<p class="agent-summary">${d.summary || ""}</p>` +
    (d.source ? `<p class="agent-source">Reference: ${d.source}</p>` : "") +
    `<p class="agent-disclaimer">🤝 Decision-support only — confirm with a human ` +
    `authenticator for high-value pairs.</p>` +
    (trace ? `<details class="agent-trace"><summary>Agent trace (${d.steps || 0} steps)` +
      `</summary><ul>${trace}</ul></details>` : "");
  agentReport.classList.remove("hidden");
  agentReport.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

(async function healthCheck() {
  const dot = $("status-dot");
  const info = $("model-info");
  try {
    const resp = await fetch("/api/health");
    const data = await resp.json();
    if (data.model_loaded) {
      dot.className = "dot ok";
      const auc = data.val_metrics && data.val_metrics.roc_auc;
      info.textContent = `model: ${data.backbone}` + (auc ? ` · val AUC ${auc.toFixed(3)}` : "");
      if (auc) $("stat-auc").textContent = auc.toFixed(2);
    } else {
      dot.className = "dot off";
      info.textContent = "no model loaded";
      banner.textContent =
        "⚠️ No trained model found. Run `python scripts/make_demo_dataset.py` " +
        "then `python scripts/train.py`, and restart the API.";
      banner.classList.remove("hidden");
    }
  } catch {
    dot.className = "dot off";
    info.textContent = "API unreachable";
    banner.textContent = "⚠️ API unreachable — start it with `uvicorn app.main:app`.";
    banner.classList.remove("hidden");
  }
})();
