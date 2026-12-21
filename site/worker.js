const runtimeURL = "https://cdn.jsdelivr.net/pyodide/v0.28.2/full/";
let runtime;

async function fetchChecked(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Could not load ${path} (${response.status}).`);
  return response;
}

async function startRuntime() {
  try {
    postMessage({ type: "progress", pct: 18, message: "Loading Python runtime (Pyodide 0.28.2)…" });
    importScripts(runtimeURL + "pyodide.js");
    const py = await loadPyodide({ indexURL: runtimeURL });
    postMessage({ type: "progress", pct: 48, message: "Loading OpenCV, scikit-image, pandas, and scikit-learn…" });
    const pyFiles = ["image_pipeline.py", "browser_runtime.py"];
    const [, ...files] = await Promise.all([
      py.loadPackage(["opencv-python", "scikit-image", "scikit-learn", "pandas"]),
      ...pyFiles.map(async (name) => new Uint8Array(await (await fetchChecked(name)).arrayBuffer())),
      (async () => new Uint8Array(await (await fetchChecked("assets/models.joblib")).arrayBuffer()))(),
    ]);
    postMessage({ type: "progress", pct: 84, message: "Initializing fitted Random Forest and SVM models…" });
    pyFiles.forEach((name, i) => py.FS.writeFile("/" + name, files[i]));
    py.FS.writeFile("/models.joblib", files[2]);
    py.runPython("import sys\nfrom pathlib import Path\nsys.path.insert(0, '/')\nfrom browser_runtime import analyze");
    postMessage({ type: "progress", pct: 95, message: "Runtime ready. Running pipeline…" });
    return py;
  } catch (error) {
    runtime = undefined;
    throw error;
  }
}

self.onmessage = async ({ data }) => {
  const { id, bytes, normalizer, tumorPercentile = 95, erosionFrac = 0.08, perturbation = "none" } = data;
  try {
    const py = await (runtime ??= startRuntime());
    postMessage({ type: "progress", id, pct: 92, message: "Processing slice and scoring both models…" });

    const tmpPath = `/tmp/slice_${id}.bin`;
    py.FS.writeFile(tmpPath, new Uint8Array(bytes));
    try {
      py.globals.set("_slice_path", tmpPath);
      py.globals.set("_norm", normalizer);
      py.globals.set("_pct", Number(tumorPercentile));
      py.globals.set("_ero", Number(erosionFrac));
      py.globals.set("_pert", String(perturbation));
      const output = py.runPython("analyze(Path(_slice_path).read_bytes(), _norm, _pct, _ero, _pert)");
      postMessage({ type: "result", id, value: JSON.parse(output) });
    } finally {
      try { py.FS.unlink(tmpPath); } catch (_) {}
    }
  } catch (error) {
    const message = error.message.split("\n").filter(Boolean).at(-1) || "The slice could not be processed.";
    postMessage({ type: "error", id, message });
  }
};
