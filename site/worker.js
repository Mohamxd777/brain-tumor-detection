const runtimeURL = "https://cdn.jsdelivr.net/pyodide/v0.28.2/full/";
let runtime;

async function fetchChecked(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Could not load ${path} (${response.status}).`);
  return response;
}

async function startRuntime() {
  try {
    postMessage({ type: "progress", message: "Loading the Python image-processing runtime…" });
    importScripts(runtimeURL + "pyodide.js");
    const py = await loadPyodide({ indexURL: runtimeURL });
    const pyFiles = ["image_pipeline.py", "browser_runtime.py"];
    const [, ...files] = await Promise.all([
      py.loadPackage(["opencv-python", "scikit-image", "scikit-learn", "pandas"]),
      ...pyFiles.map(async (name) => new Uint8Array(await (await fetchChecked(name)).arrayBuffer())),
      (async () => new Uint8Array(await (await fetchChecked("assets/models.joblib")).arrayBuffer()))(),
    ]);
    pyFiles.forEach((name, i) => py.FS.writeFile("/" + name, files[i]));
    py.FS.writeFile("/models.joblib", files[2]);
    py.runPython("import sys\nfrom pathlib import Path\nsys.path.insert(0, '/')\nfrom browser_runtime import analyze");
    return py;
  } catch (error) {
    runtime = undefined;
    throw error;
  }
}

self.onmessage = async ({ data }) => {
  const { id, bytes, normalizer } = data;
  try {
    const py = await (runtime ??= startRuntime());
    postMessage({ type: "progress", id, message: "Processing the slice and scoring both models…" });

    // Write image bytes to Pyodide FS so Python receives native `bytes` (not a JsProxy)
    const tmpPath = `/tmp/slice_${id}.bin`;
    py.FS.writeFile(tmpPath, new Uint8Array(bytes));
    try {
      py.globals.set("_slice_path", tmpPath);
      py.globals.set("_norm", normalizer);
      const output = py.runPython("analyze(Path(_slice_path).read_bytes(), _norm)");
      postMessage({ type: "result", id, value: JSON.parse(output) });
    } finally {
      try { py.FS.unlink(tmpPath); } catch (_) {}
    }
  } catch (error) {
    const message = error.message.split("\n").filter(Boolean).at(-1) || "The slice could not be processed.";
    postMessage({ type: "error", id, message });
  }
};
