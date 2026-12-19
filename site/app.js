const STAGES = [
  { key: "original", tab: "1. Original", title: "Original slice", desc: "The input image is decoded in grayscale before the pipeline runs." },
  { key: "cropped", tab: "2. Crop", title: "Margin crop", desc: "Black background borders are removed around the largest outer head contour." },
  { key: "denoised", tab: "3. Resize", title: "Resize & 3×3 median", desc: "Aspect-preserving resize to 256 × 256 with zero padding and 3 × 3 median denoising." },
  { key: "normalized", tab: "4. Normalize", title: "Intensity normalization", desc: "Applies the selected normalization (percentile stretch, histogram equalization, or CLAHE)." },
  { key: "head", tab: "5. Head", title: "Head mask", desc: "Otsu thresholding and hole filling isolate the full head silhouette." },
  { key: "brain", tab: "6. Brain", title: "Eroded brain mask", desc: "Size-scaled elliptical erosion drops the bright outer skull ring." },
  { key: "candidate", tab: "7. Candidate", title: "Bright candidate", desc: "95th-percentile threshold inside the brain, 5 × 5 opening, and largest connected component." },
  { key: "overlay", tab: "8. Outline", title: "Candidate outline on MRI", desc: "Selected candidate mapped back to original coordinates. Drag the slider to compare before and after." },
  { key: "output", tab: "9. Output", title: "Model output & features", desc: "Classification results from both fitted models and key handcrafted measurements." },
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

const el = {
  drop: document.getElementById("drop"),
  upload: document.getElementById("upload"),
  random: document.getElementById("random"),
  source: document.getElementById("source"),
  normalization: document.getElementById("normalization"),
  family: document.getElementById("family"),
  route: document.getElementById("route"),
  run: document.getElementById("run"),
  workspace: document.getElementById("workspace"),
  dimensions: document.getElementById("dimensions"),
  stageTabs: document.getElementById("stage-tabs"),
  frame: document.getElementById("frame"),
  stageImage: document.getElementById("stage-image"),
  beforeImage: document.getElementById("before-image"),
  divider: document.getElementById("divider"),
  output: document.getElementById("output"),
  stageTitle: document.getElementById("stage-title"),
  stageDesc: document.getElementById("stage-description"),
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

let reqCounter = 0;
let samples = [];
let currentSlice = null; // { key, name, note, bytes, previewUrl }
let currentNorm = el.normalization.value;
let currentResult = null;
let stageIndex = 0;

worker.onmessage = ({ data }) => {
  if (data.type === "progress") {
    el.status.textContent = data.message;
    return;
  }
  const job = pending.get(data.id);
  if (!job) return;
  pending.delete(data.id);
  if (data.type === "result") job.resolve(data.value);
  else job.reject(new Error(data.message || "Processing failed."));
};

function runWorker(bytes, normalizer) {
  const key = `${currentSlice.key}::${normalizer}`;
  if (cache.has(key)) return Promise.resolve(cache.get(key));
  const id = ++reqCounter;
  return new Promise((resolve, reject) => {
    pending.set(id, {
      resolve: (val) => { cache.set(key, val); resolve(val); },
      reject,
    });
    worker.postMessage({ id, bytes, normalizer });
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

function renderOutput(res) {
  const fam = el.family.value;
  const rte = el.route.value;
  const chosen = res.results[fam][rte];
  const otherFam = fam === "svm" ? "forest" : "svm";
  const other = res.results[otherFam][rte];
  const famName = fam === "svm" ? "RBF SVM" : "Random Forest";
  const otherName = otherFam === "svm" ? "RBF SVM" : "Random Forest";
  const rteName = rte === "cascade" ? "Two-stage" : "Direct four-class";
  const f = res.features;

  el.output.innerHTML = `
    <p class="eyebrow"><span></span> ${famName} · ${rteName} (${NORM_NAMES[currentNorm]})</p>
    <div class="output-name">${formatLabel(chosen.label)}</div>
    <p>Model score: <strong>${(chosen.score * 100).toFixed(1)}%</strong>${chosen.gate !== null ? ` · Tumor gate: <strong>${(chosen.gate * 100).toFixed(1)}%</strong>` : ""} · Candidate location: <strong>${res.location}</strong></p>
    <p>${otherName} (${rteName}): <strong>${formatLabel(other.label)}</strong> (${(other.score * 100).toFixed(1)}%)</p>
    <p>Key features — Area rel: <strong>${f.area_rel.toFixed(3)}</strong> · Solidity: <strong>${f.solidity.toFixed(3)}</strong> · Ring contrast: <strong>${f.ring_contrast.toFixed(3)}</strong> · Symmetry diff: <strong>${f.sym_diff.toFixed(3)}</strong></p>
    <p class="control-note">Educational course output only. Models were fitted on stretch-normalized training features.</p>
  `;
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
    el.frame.hidden = false;
    el.output.hidden = true;
    el.beforeImage.hidden = true;
    el.divider.hidden = true;
    el.revealControl.hidden = true;
    el.prev.disabled = true;
    el.next.disabled = true;
    return;
  }

  el.prev.disabled = stageIndex === 0;
  el.next.disabled = stageIndex === STAGES.length - 1;

  if (st.key === "output") {
    el.frame.hidden = true;
    el.output.hidden = false;
    el.revealControl.hidden = true;
    renderOutput(currentResult);
    return;
  }

  el.frame.hidden = false;
  el.output.hidden = true;
  el.stageImage.src = currentResult.frames[st.key];
  el.stageImage.alt = st.title;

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

async function selectSlice(slice) {
  currentSlice = slice;
  clearResults();
  el.stageImage.src = slice.previewUrl;
  el.stageImage.alt = slice.name;
  el.dimensions.textContent = "Grayscale MRI";
  el.source.textContent = slice.note;
  el.run.disabled = false;
  el.status.textContent = "Slice loaded. Click Run pipeline to inspect all stages.";
}

async function loadRandomSample() {
  if (!samples.length) return;
  const pick = samples[Math.floor(Math.random() * samples.length)];
  const resp = await fetch(pick.url);
  if (!resp.ok) throw new Error(`Could not load sample ${pick.url}.`);
  const buf = await resp.arrayBuffer();
  await selectSlice({
    key: pick.url,
    name: `${formatLabel(pick.label)} sample`,
    note: `Held-out sample: ${pick.source} (${formatLabel(pick.label)})`,
    bytes: new Uint8Array(buf),
    previewUrl: pick.url,
  });
}

async function handleFile(file) {
  if (!file) return;
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
    el.status.textContent = "Unsupported file type. Choose a JPEG, PNG, or WebP image.";
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    el.status.textContent = "Image exceeds the 10 MB limit.";
    return;
  }
  const buf = await file.arrayBuffer();
  const previewUrl = URL.createObjectURL(file);
  await selectSlice({
    key: `upload:${file.name}:${file.size}:${file.lastModified}`,
    name: file.name,
    note: `Local upload: ${file.name} (processed in browser)`,
    bytes: new Uint8Array(buf),
    previewUrl,
  });
}

async function runPipeline() {
  if (!currentSlice) return;
  currentNorm = el.normalization.value;
  el.workspace.setAttribute("aria-busy", "true");
  el.run.disabled = true;
  el.compareRun.disabled = true;
  try {
    const res = await runWorker(currentSlice.bytes, currentNorm);
    currentResult = res;
    el.dimensions.textContent = `${res.width} × ${res.height} px · ${NORM_NAMES[currentNorm]}`;
    stageIndex = 7; // Show candidate outline first
    renderStage();
    el.compareRun.disabled = false;
    const chosen = res.results[el.family.value][el.route.value];
    el.status.textContent = `Done: ${formatLabel(chosen.label)} (${(chosen.score * 100).toFixed(1)}%). Inspect all 9 stages above.`;
  } catch (err) {
    el.status.textContent = err.message;
  } finally {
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
  el.status.textContent = `Comparing ${NORM_NAMES[currentNorm]} vs ${NORM_NAMES[secondNorm]}…`;
  try {
    const secondRes = await runWorker(currentSlice.bytes, secondNorm);
    const items = [
      { norm: currentNorm, res: currentResult },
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
    el.status.textContent = `Comparison ready (${fam === "svm" ? "RBF SVM" : "Random Forest"}, ${rte === "cascade" ? "Two-stage" : "Direct"}).`;
  } catch (err) {
    el.status.textContent = err.message;
  } finally {
    el.compareRun.disabled = false;
  }
}

// Event wiring
el.random.addEventListener("click", () => loadRandomSample().catch((e) => { el.status.textContent = e.message; }));
el.upload.addEventListener("change", (e) => handleFile(e.target.files?.[0]));
el.drop.addEventListener("dragover", (e) => { e.preventDefault(); el.drop.classList.add("active"); });
el.drop.addEventListener("dragleave", () => el.drop.classList.remove("active"));
el.drop.addEventListener("drop", (e) => {
  e.preventDefault();
  el.drop.classList.remove("active");
  handleFile(e.dataTransfer?.files?.[0]);
});

el.run.addEventListener("click", runPipeline);
el.compareRun.addEventListener("click", runComparison);
el.family.addEventListener("change", () => { if (currentResult) renderStage(); });
el.route.addEventListener("change", () => { if (currentResult) renderStage(); });
el.prev.addEventListener("click", () => { if (stageIndex > 0) { stageIndex--; renderStage(); } });
el.next.addEventListener("click", () => { if (stageIndex < STAGES.length - 1) { stageIndex++; renderStage(); } });
el.reveal.addEventListener("input", (e) => setReveal(e.target.value));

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
    el.status.textContent = err.message;
  });
