const STAGES = [
  { key: "original", tab: "1. Original", title: "Original slice", desc: "The input image is decoded in grayscale (with any selected robustness perturbation applied)." },
  { key: "cropped", tab: "2. Crop", title: "Margin crop", desc: "Black background borders are removed around the largest outer head contour." },
  { key: "denoised", tab: "3. Resize", title: "Resize & 3×3 median", desc: "Aspect-preserving resize to 256 × 256 with zero padding and 3 × 3 median denoising." },
  { key: "normalized", tab: "4. Normalize", title: "Intensity normalization", desc: "Applies the selected normalization. The histogram below compares nonzero pixel intensities before and after." },
  { key: "head", tab: "5. Head", title: "Head mask", desc: "Otsu thresholding and hole filling isolate the full head silhouette." },
  { key: "brain", tab: "6. Brain", title: "Eroded brain mask", desc: "Size-scaled elliptical erosion drops the bright outer skull ring." },
  { key: "candidate", tab: "7. Candidate", title: "Bright candidate", desc: "High-percentile threshold inside the brain, 5 × 5 opening, and largest connected component." },
  { key: "overlay", tab: "8. Outline", title: "Candidate outline on MRI", desc: "Selected candidate mapped back to original coordinates. Drag the slider to compare before and after." },
  { key: "output", tab: "9. Output", title: "Model output & features", desc: "2×2 model comparison, probability bars, candidate location badge, and all 38 handcrafted features." },
];

const LABELS = {
  glioma: "Glioma",
  meningioma: "Meningioma",
  pituitary: "Pituitary tumor",
  notumor: "No tumor",
};

const NORM_NAMES = {
  stretch: "Percentile stretch",
  hist_eq: "Histogram equalization",
  clahe: "CLAHE",
};

const PERT_NAMES = {
  none: "Original",
  noise: "Gaussian noise (σ=12)",
  dim: "30% dimmer",
  bright: "30% brighter",
  blur: "5×5 blur",
  rot_m10: "Rotate −10°",
  rot_p10: "Rotate +10°",
};

const FEATURE_GROUPS = [
  ["Whole-brain", ["brain_mean", "brain_std", "brain_skew", "brain_entropy"]],
  ["Symmetry", ["sym_diff", "sym_cand"]],
  ["Intensity & Contrast", ["mean_int", "max_int", "std_int", "ring_contrast"]],
  ["Position", ["cx", "cy", "center_distance", "border_distance"]],
  ["Shape", ["has_cand", "area", "area_rel", "perimeter", "solidity", "eccentricity", "extent", "circularity", "major_axis", "minor_axis"]],
  ["GLCM Texture", ["glcm_contrast", "glcm_homog", "glcm_energy", "glcm_corr"]],
  ["LBP Texture (10 bins)", ["lbp_0", "lbp_1", "lbp_2", "lbp_3", "lbp_4", "lbp_5", "lbp_6", "lbp_7", "lbp_8", "lbp_9"]],
];

const el = {
  heroBefore: document.getElementById("hero-before"),
  heroDivider: document.getElementById("hero-divider"),
  heroReveal: document.getElementById("hero-reveal"),
  drop: document.getElementById("drop"),
  upload: document.getElementById("upload"),
  random: document.getElementById("random"),
  classPills: document.getElementById("class-pills"),
  failurePreset: document.getElementById("failure-preset"),
  source: document.getElementById("source"),
  normalization: document.getElementById("normalization"),
  perturbation: document.getElementById("perturbation"),
  family: document.getElementById("family"),
  route: document.getElementById("route"),
  tumorPct: document.getElementById("tumor-pct"),
  tumorPctVal: document.getElementById("tumor-pct-val"),
  erosionFrac: document.getElementById("erosion-frac"),
  erosionFracVal: document.getElementById("erosion-frac-val"),
  resetParams: document.getElementById("reset-params"),
  run: document.getElementById("run"),
  workspace: document.getElementById("workspace"),
  progressTrack: document.getElementById("progress-track"),
  progressFill: document.getElementById("progress-fill"),
  pixelProbe: document.getElementById("pixel-probe"),
  dimensions: document.getElementById("dimensions"),
  stageTabs: document.getElementById("stage-tabs"),
  frame: document.getElementById("frame"),
  stageImage: document.getElementById("stage-image"),
  beforeImage: document.getElementById("before-image"),
  divider: document.getElementById("divider"),
  output: document.getElementById("output"),
  histogramPanel: document.getElementById("histogram-panel"),
  stageTitle: document.getElementById("stage-title"),
  stageDesc: document.getElementById("stage-description"),
  zoomToggle: document.getElementById("zoom-toggle"),
  downloadOverlay: document.getElementById("download-overlay"),
  prev: document.getElementById("prev"),
  next: document.getElementById("next"),
  revealControl: document.getElementById("reveal-control"),
  reveal: document.getElementById("reveal"),
  status: document.getElementById("status"),
  compareMethod: document.getElementById("compare-method"),
  compareRun: document.getElementById("compare-run"),
  comparison: document.getElementById("comparison"),
};

const worker = new Worker("worker.js");
const pending = new Map();
const cache = new Map();
const classCursor = { glioma: 0, meningioma: 0, pituitary: 0, notumor: 0 };
const TRICKY_CASES = [
  { url: "assets/slices/glioma-2.jpg", pert: "none", note: "Tricky case 1/3 (Glioma): test whether the 95th-percentile candidate locks onto tumor or normal bright tissue." },
  { url: "assets/slices/meningioma-2.jpg", pert: "rot_p10", note: "Tricky case 2/3 (Meningioma + 10° rotation): demonstrates sensitivity to head rotation from Section 6." },
  { url: "assets/slices/pituitary-2.jpg", pert: "dim", note: "Tricky case 3/3 (Pituitary, 30% dimmer): inspect how brightness shifts affect the gate probability and outline." },
];
const probeCanvas = document.createElement("canvas");
const probeCtx = probeCanvas.getContext("2d", { willReadFrequently: true });

let reqCounter = 0;
let samples = [];
let trickyCursor = 0;
let isZoomed = false;
let currentSlice = null;
let currentSettings = null;
let currentResult = null;
let stageIndex = 0;

function setProgress(pct, message) {
  if (typeof pct === "number") {
    el.progressTrack.hidden = false;
    el.progressFill.style.width = `${Math.max(4, Math.min(100, pct))}%`;
  }
  if (message) {
    el.status.classList.remove("error");
    el.status.textContent = message;
  }
}

function hideProgress() {
  el.progressTrack.hidden = true;
  el.progressFill.style.width = "0%";
}

worker.onmessage = ({ data }) => {
  if (data.type === "progress") {
    setProgress(data.pct, data.message);
    return;
  }
  const job = pending.get(data.id);
  if (!job) return;
  pending.delete(data.id);
  if (data.type === "result") job.resolve(data.value);
  else job.reject(new Error(data.message || "Processing failed."));
};

function getSettings(overrideNorm) {
  return {
    normalizer: overrideNorm || el.normalization.value,
    tumorPercentile: Number(el.tumorPct.value),
    erosionFrac: Number(el.erosionFrac.value),
    perturbation: el.perturbation.value,
  };
}

function runWorker(bytes, settings) {
  const key = `${currentSlice.key}::${settings.normalizer}::${settings.tumorPercentile}::${settings.erosionFrac}::${settings.perturbation}`;
  if (cache.has(key)) return Promise.resolve(cache.get(key));
  const id = ++reqCounter;
  return new Promise((resolve, reject) => {
    pending.set(id, {
      resolve: (val) => { cache.set(key, val); resolve(val); },
      reject,
    });
    worker.postMessage({ id, bytes, ...settings });
  });
}

function formatLabel(raw) {
  return LABELS[raw] || raw;
}

function buildStageTabs() {
  el.stageTabs.innerHTML = "";
  STAGES.forEach((st, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = st.tab;
    btn.disabled = !currentResult;
    btn.setAttribute("aria-pressed", String(idx === stageIndex));
    btn.addEventListener("click", () => { stageIndex = idx; renderStage(); });
    el.stageTabs.appendChild(btn);
  });
}

function setReveal(pct) {
  const val = `${pct}%`;
  el.beforeImage.style.setProperty("--reveal", val);
  el.divider.style.setProperty("--reveal", val);
}

function setHeroReveal(pct) {
  const val = `${pct}%`;
  el.heroBefore.style.setProperty("--reveal", val);
  el.heroDivider.style.setProperty("--reveal", val);
}

function renderHistogram(histograms, normKey) {
  if (!histograms) {
    el.histogramPanel.hidden = true;
    return;
  }
  const bins = histograms.before.length;
  const w = 320;
  const h = 72;
  const bw = w / bins;
  const beforeBars = histograms.before.map((v, i) => {
    const bh = Math.max(1, v * (h - 6));
    return `<rect x="${(i * bw).toFixed(1)}" y="${(h - bh).toFixed(1)}" width="${(bw - 1).toFixed(1)}" height="${bh.toFixed(1)}" fill="rgba(170,177,194,0.42)"/>`;
  }).join("");
  const afterPoints = histograms.after.map((v, i) => {
    const x = (i + 0.5) * bw;
    const y = h - Math.max(1, v * (h - 6));
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");

  el.histogramPanel.innerHTML = `
    <div class="hist-head">
      <strong>Nonzero pixel intensity distribution (0 → 255)</strong>
      <div class="hist-legend">
        <span><i style="background:rgba(170,177,194,0.55)"></i>Before (denoised)</span>
        <span><i style="background:#91dcf2"></i>After (${NORM_NAMES[normKey]})</span>
      </div>
    </div>
    <svg class="hist-svg" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-label="Intensity histogram before and after normalization">
      ${beforeBars}
      <polyline fill="none" stroke="#91dcf2" stroke-width="2" points="${afterPoints}"/>
    </svg>
  `;
  el.histogramPanel.hidden = false;
}

function renderOutput(res) {
  const fam = el.family.value;
  const rte = el.route.value;
  const chosen = res.results[fam][rte];
  const famName = fam === "svm" ? "RBF SVM" : "Random Forest";
  const rteName = rte === "cascade" ? "Two-stage" : "Direct four-class";
  const f = res.features;
  const matrixCells = [
    ["svm", "cascade", "RBF SVM · Two-stage"],
    ["svm", "direct", "RBF SVM · Direct"],
    ["forest", "cascade", "Random Forest · Two-stage"],
    ["forest", "direct", "Random Forest · Direct"],
  ].map(([mFam, mRte, title]) => {
    const r = res.results[mFam][mRte];
    const isActive = mFam === fam && mRte === rte;
    return `
      <div class="model-cell${isActive ? " active" : ""}">
        <small>${title}</small>
        <strong>${formatLabel(r.label)}</strong>
        <span>${(r.score * 100).toFixed(1)}%${r.gate !== null ? ` · gate ${(r.gate * 100).toFixed(0)}%` : ""}</span>
      </div>
    `;
  }).join("");

  const groupsHtml = FEATURE_GROUPS.map(([name, keys]) => `
    <div class="feat-group">
      <h4>${name}</h4>
      <div class="feat-list">
        ${keys.map((k) => `<div><span>${k}</span><strong>${Number(f[k] ?? 0).toFixed(k === "area" || k === "has_cand" ? 0 : 3)}</strong></div>`).join("")}
      </div>
    </div>
  `).join("");

  const s = currentSettings;
  el.output.innerHTML = `
    <div class="output-top">
      <p class="eyebrow"><span></span> ${famName} · ${rteName} (${NORM_NAMES[s.normalizer]})</p>
      <span class="loc-badge">Location: ${res.location}</span>
    </div>
    <div class="output-name">${formatLabel(chosen.label)}</div>
    <div class="bar-group">
      <div class="bar-row">
        <span>Model score</span>
        <div class="bar-track"><i style="width:${(chosen.score * 100).toFixed(1)}%"></i></div>
        <strong>${(chosen.score * 100).toFixed(1)}%</strong>
      </div>
      ${chosen.gate !== null ? `
      <div class="bar-row">
        <span>Tumor gate P(tumor)</span>
        <div class="bar-track"><i class="gate" style="width:${(chosen.gate * 100).toFixed(1)}%"></i></div>
        <strong>${(chosen.gate * 100).toFixed(1)}%</strong>
      </div>` : ""}
    </div>
    <div class="model-matrix" aria-label="2 by 2 model comparison">${matrixCells}</div>
    <details class="feature-drawer">
      <summary>38 handcrafted features</summary>
      <div class="feat-groups">${groupsHtml}</div>
      <div class="feat-actions">
        <button id="download-json" type="button" class="text-btn">Download features JSON</button>
      </div>
    </details>
    <p class="control-note">Perturbation: ${PERT_NAMES[s.perturbation]} · Percentile: ${s.tumorPercentile}% · Erosion: ${s.erosionFrac.toFixed(2)}. Educational course output only.</p>
  `;

  document.getElementById("download-json")?.addEventListener("click", () => {
    const blob = new Blob([JSON.stringify({
      source: currentSlice?.note,
      settings: currentSettings,
      location: res.location,
      results: res.results,
      features: res.features,
    }, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "mri-slice-features.json";
    a.click();
    URL.revokeObjectURL(a.href);
  });
}

function setZoom(on) {
  isZoomed = Boolean(on);
  el.frame.classList.toggle("zoomed", isZoomed);
  el.zoomToggle.setAttribute("aria-pressed", String(isZoomed));
  el.zoomToggle.textContent = isZoomed ? "Zoom 1×" : "Zoom 2×";
}

function syncProbeCanvas() {
  const img = el.stageImage;
  if (!img.naturalWidth || !img.naturalHeight) return;
  probeCanvas.width = img.naturalWidth;
  probeCanvas.height = img.naturalHeight;
  probeCtx.drawImage(img, 0, 0);
}

function renderStage() {
  const st = STAGES[stageIndex];
  el.stageTitle.textContent = st.title;
  el.stageDesc.textContent = st.desc;

  [...el.stageTabs.children].forEach((btn, idx) => {
    btn.disabled = !currentResult;
    btn.setAttribute("aria-pressed", String(idx === stageIndex));
  });

  if (!currentResult) {
    setZoom(false);
    el.frame.hidden = false;
    el.output.hidden = true;
    el.beforeImage.hidden = true;
    el.divider.hidden = true;
    el.revealControl.hidden = true;
    el.histogramPanel.hidden = true;
    el.zoomToggle.hidden = true;
    el.downloadOverlay.hidden = true;
    el.pixelProbe.hidden = true;
    el.prev.disabled = true;
    el.next.disabled = true;
    return;
  }

  el.prev.disabled = stageIndex === 0;
  el.next.disabled = stageIndex === STAGES.length - 1;
  el.zoomToggle.hidden = st.key === "output";
  el.downloadOverlay.hidden = st.key !== "overlay";

  if (st.key === "output") {
    setZoom(false);
    el.frame.hidden = true;
    el.output.hidden = false;
    el.revealControl.hidden = true;
    el.histogramPanel.hidden = true;
    el.pixelProbe.hidden = true;
    renderOutput(currentResult);
    return;
  }

  el.frame.hidden = false;
  el.output.hidden = true;
  el.stageImage.src = currentResult.frames[st.key];
  el.stageImage.alt = st.title;

  if (st.key === "normalized") {
    renderHistogram(currentResult.histograms, currentSettings.normalizer);
  } else {
    el.histogramPanel.hidden = true;
  }

  const showReveal = st.key === "overlay";
  el.beforeImage.hidden = !showReveal;
  el.divider.hidden = !showReveal;
  el.revealControl.hidden = !showReveal;
  if (showReveal) {
    el.beforeImage.src = currentResult.frames.original;
    setReveal(el.reveal.value);
  }
}

function clearResults() {
  currentResult = null;
  stageIndex = 0;
  el.comparison.hidden = true;
  el.comparison.innerHTML = "";
  el.compareRun.disabled = true;
  renderStage();
}

function highlightClassPill(label) {
  [...el.classPills.querySelectorAll("button")].forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.class === label);
  });
}

async function selectSlice(slice) {
  currentSlice = slice;
  clearResults();
  highlightClassPill(slice.label || null);
  el.stageImage.src = slice.previewUrl;
  el.stageImage.alt = slice.name;
  el.dimensions.textContent = "Grayscale MRI";
  el.source.textContent = slice.note;
  el.run.disabled = false;
  el.status.classList.remove("error");
  el.status.textContent = "Slice loaded. Click Run pipeline to inspect all stages.";
}

async function loadSample(pick) {
  const resp = await fetch(pick.url);
  if (!resp.ok) throw new Error(`Could not load sample ${pick.url}.`);
  const buf = await resp.arrayBuffer();
  await selectSlice({
    key: pick.url,
    label: pick.label,
    name: `${formatLabel(pick.label)} sample`,
    note: `Held-out sample: ${pick.source} (${formatLabel(pick.label)})`,
    bytes: new Uint8Array(buf),
    previewUrl: pick.url,
  });
}

async function loadRandomSample() {
  if (!samples.length) return;
  const pick = samples[Math.floor(Math.random() * samples.length)];
  await loadSample(pick);
}

async function loadClassSample(cls) {
  const group = samples.filter((s) => s.label === cls);
  if (!group.length) return;
  const idx = classCursor[cls] % group.length;
  classCursor[cls] = idx + 1;
  await loadSample(group[idx]);
}

async function handleFile(file) {
  if (!file) return;
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
    el.status.classList.add("error");
    el.status.textContent = "Unsupported file type. Choose a JPEG, PNG, or WebP image.";
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    el.status.classList.add("error");
    el.status.textContent = "Image exceeds the 10 MB limit.";
    return;
  }
  const buf = await file.arrayBuffer();
  const previewUrl = URL.createObjectURL(file);
  await selectSlice({
    key: `upload:${file.name}:${file.size}:${file.lastModified}`,
    label: null,
    name: file.name,
    note: `Local upload: ${file.name} (processed in browser)`,
    bytes: new Uint8Array(buf),
    previewUrl,
  });
}

async function runPipeline() {
  if (!currentSlice) return;
  currentSettings = getSettings();
  el.workspace.setAttribute("aria-busy", "true");
  el.run.disabled = true;
  el.compareRun.disabled = true;
  setProgress(12, "Preparing pipeline…");
  try {
    const res = await runWorker(currentSlice.bytes, currentSettings);
    currentResult = res;
    const pertTag = currentSettings.perturbation !== "none" ? ` · ${PERT_NAMES[currentSettings.perturbation]}` : "";
    el.dimensions.textContent = `${res.width} × ${res.height} px · ${NORM_NAMES[currentSettings.normalizer]}${pertTag}`;
    stageIndex = 7; // Candidate outline
    renderStage();
    el.compareRun.disabled = false;
    const chosen = res.results[el.family.value][el.route.value];
    el.status.classList.remove("error");
    el.status.textContent = `Done: ${formatLabel(chosen.label)} (${(chosen.score * 100).toFixed(1)}%) · Location: ${res.location}. Use ← / → to inspect all 9 stages.`;
  } catch (err) {
    el.status.classList.add("error");
    el.status.textContent = err.message;
  } finally {
    hideProgress();
    el.workspace.setAttribute("aria-busy", "false");
    el.run.disabled = false;
  }
}

async function runComparison() {
  if (!currentSlice || !currentResult) return;
  const secondNorm = el.compareMethod.value;
  const fam = el.family.value;
  const rte = el.route.value;
  el.compareRun.disabled = true;
  setProgress(55, `Comparing ${NORM_NAMES[currentSettings.normalizer]} vs ${NORM_NAMES[secondNorm]}…`);
  try {
    const secondRes = await runWorker(currentSlice.bytes, getSettings(secondNorm));
    const items = [
      { norm: currentSettings.normalizer, res: currentResult },
      { norm: secondNorm, res: secondRes },
    ];
    el.comparison.innerHTML = items.map(({ norm, res }) => {
      const pred = res.results[fam][rte];
      return `
        <figure>
          <img src="${res.frames.overlay}" alt="${NORM_NAMES[norm]} outline">
          <figcaption>
            <strong>${NORM_NAMES[norm]} · ${formatLabel(pred.label)} (${(pred.score * 100).toFixed(1)}%)</strong>
            Location: ${res.location} · Ring contrast: ${res.features.ring_contrast.toFixed(3)}
          </figcaption>
        </figure>
      `;
    }).join("");
    el.comparison.hidden = false;
    el.status.classList.remove("error");
    el.status.textContent = `Comparison ready (${fam === "svm" ? "RBF SVM" : "Random Forest"}, ${rte === "cascade" ? "Two-stage" : "Direct"}).`;
  } catch (err) {
    el.status.classList.add("error");
    el.status.textContent = err.message;
  } finally {
    hideProgress();
    el.compareRun.disabled = false;
  }
}

// Event wiring
el.heroReveal.addEventListener("input", (e) => setHeroReveal(e.target.value));
setHeroReveal(el.heroReveal.value);

el.random.addEventListener("click", () => loadRandomSample().catch((e) => { el.status.textContent = e.message; }));
el.classPills.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-class]");
  if (!btn) return;
  loadClassSample(btn.dataset.class).catch((err) => { el.status.textContent = err.message; });
});

el.failurePreset.addEventListener("click", async () => {
  const preset = TRICKY_CASES[trickyCursor % TRICKY_CASES.length];
  trickyCursor += 1;
  const match = samples.find((s) => s.url === preset.url);
  if (!match) return;
  el.perturbation.value = preset.pert;
  try {
    await loadSample(match);
    el.source.textContent = preset.note;
    await runPipeline();
  } catch (err) {
    el.status.classList.add("error");
    el.status.textContent = err.message;
  }
});

el.stageImage.addEventListener("load", syncProbeCanvas);
el.frame.addEventListener("mousemove", (e) => {
  const rect = el.stageImage.getBoundingClientRect();
  if (!rect.width || !rect.height || !probeCanvas.width) return;
  const rx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  const ry = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
  el.frame.style.setProperty("--zx", `${(rx * 100).toFixed(1)}%`);
  el.frame.style.setProperty("--zy", `${(ry * 100).toFixed(1)}%`);
  const px = Math.min(probeCanvas.width - 1, Math.floor(rx * probeCanvas.width));
  const py = Math.min(probeCanvas.height - 1, Math.floor(ry * probeCanvas.height));
  const [r, g, b] = probeCtx.getImageData(px, py, 1, 1).data;
  const gray = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
  el.pixelProbe.textContent = `(${px}, ${py}) · I=${gray}`;
  el.pixelProbe.hidden = false;
});
el.frame.addEventListener("mouseleave", () => { el.pixelProbe.hidden = true; });
el.frame.addEventListener("click", () => { if (currentResult && STAGES[stageIndex].key !== "output") setZoom(!isZoomed); });
el.zoomToggle.addEventListener("click", () => setZoom(!isZoomed));

el.upload.addEventListener("change", (e) => handleFile(e.target.files?.[0]));
el.drop.addEventListener("dragover", (e) => { e.preventDefault(); el.drop.classList.add("active"); });
el.drop.addEventListener("dragleave", () => el.drop.classList.remove("active"));
el.drop.addEventListener("drop", (e) => {
  e.preventDefault();
  el.drop.classList.remove("active");
  handleFile(e.dataTransfer?.files?.[0]);
});

el.tumorPct.addEventListener("input", () => { el.tumorPctVal.textContent = `${el.tumorPct.value}%`; });
el.erosionFrac.addEventListener("input", () => { el.erosionFracVal.textContent = Number(el.erosionFrac.value).toFixed(2); });
el.resetParams.addEventListener("click", () => {
  el.tumorPct.value = "95";
  el.tumorPctVal.textContent = "95%";
  el.erosionFrac.value = "0.08";
  el.erosionFracVal.textContent = "0.08";
  el.perturbation.value = "none";
});

el.downloadOverlay.addEventListener("click", () => {
  if (!currentResult?.frames?.overlay) return;
  const a = document.createElement("a");
  a.href = currentResult.frames.overlay;
  a.download = "mri-candidate-outline.png";
  a.click();
});

el.run.addEventListener("click", runPipeline);
el.compareRun.addEventListener("click", runComparison);
el.family.addEventListener("change", () => { if (currentResult) renderStage(); });
el.route.addEventListener("change", () => { if (currentResult) renderStage(); });
el.prev.addEventListener("click", () => { if (stageIndex > 0) { stageIndex--; renderStage(); } });
el.next.addEventListener("click", () => { if (stageIndex < STAGES.length - 1) { stageIndex++; renderStage(); } });
el.reveal.addEventListener("input", (e) => setReveal(e.target.value));

document.addEventListener("keydown", (e) => {
  if (!currentResult) return;
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
  if (e.key === "ArrowLeft" && stageIndex > 0) { stageIndex--; renderStage(); }
  else if (e.key === "ArrowRight" && stageIndex < STAGES.length - 1) { stageIndex++; renderStage(); }
});

// Initialize
buildStageTabs();
renderStage();
fetch("assets/samples.json")
  .then((r) => r.json())
  .then((data) => {
    samples = data;
    return loadRandomSample();
  })
  .catch((err) => {
    el.source.textContent = "Could not load sample manifest.";
    el.status.classList.add("error");
    el.status.textContent = err.message;
  });
