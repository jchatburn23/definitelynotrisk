// Shared by the game page (app.js) and the calibration page (calibrate.js):
// loading Python, reading map.json, fitting the map image to the window and
// saving JSON files.
// No game rules and no map data live here (CLAUDE.md ground rule 1 and
// section 9): territory names come from the engine, positions from map.json.

export const PYODIDE_VERSION = "314.0.8"; // pinned: Python 3.14.2, numpy 2.4.6
const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const APP_DIR = "/home/pyodide/app"; // where the Python files go inside Pyodide

// The app screenshot. scripts/serve_local.py serves it straight from
// assets/private/map.png; it is never copied into web/ (ground rule 8).
export const MAP_IMAGE = "/private/map.png";

export const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export async function fetchOk(url) {
  const response = await fetch(url, { cache: "no-cache" }); // pick up rebuilds and saves
  if (!response.ok) throw new Error(`couldn't load ${url} (HTTP ${response.status})`);
  return response;
}

async function copyIntoPyodide(pyodide, url, path) {
  const bytes = new Uint8Array(await (await fetchOk(url)).arrayBuffer());
  pyodide.FS.mkdirTree(path.slice(0, path.lastIndexOf("/")));
  pyodide.FS.writeFile(path, bytes);
}

// Load Pyodide and numpy, copy in the files listed in py/manifest.json (made
// by scripts/build_web.py) plus bridge.py, and import bridge.
export async function startPython(setStatus) {
  if (location.protocol === "file:") {
    throw new Error("open this page through the local server (python scripts/serve_local.py), not as a file");
  }
  setStatus(`Loading Pyodide ${PYODIDE_VERSION}…`);
  const { loadPyodide } = await import(`${PYODIDE_URL}pyodide.mjs`);
  const pyodide = await loadPyodide({ indexURL: PYODIDE_URL });

  setStatus("Loading numpy…");
  await pyodide.loadPackage("numpy");

  setStatus("Loading the engine…");
  let manifest;
  try {
    manifest = await (await fetchOk("py/manifest.json")).json();
  } catch (err) {
    throw new Error("web/py/manifest.json is missing: run `python scripts/build_web.py` first");
  }
  await Promise.all([
    ...manifest.files.map((file) => copyIntoPyodide(pyodide, `py/${file}`, `${APP_DIR}/${file}`)),
    copyIntoPyodide(pyodide, "bridge.py", `${APP_DIR}/bridge.py`),
  ]);
  pyodide.runPython(`import sys; sys.path.insert(0, "${APP_DIR}")`);
  const bridge = pyodide.pyimport("bridge");
  const versions = { pyodide: PYODIDE_VERSION, ...JSON.parse(bridge.versions()) };
  return { pyodide, bridge, manifest, versions };
}

// Read map.json. Returns { positions, missing }: positions keyed by territory
// id, and the territories that have no usable position (all 42 when map.json
// is still empty).
export async function loadPositions(territories) {
  let data = {};
  try {
    data = await (await fetchOk("map.json")).json();
  } catch (err) {
    console.warn("map.json couldn't be read:", err);
  }
  const ok = (v) => typeof v === "number" && v >= 0 && v <= 1;
  const positions = {};
  const missing = [];
  for (const t of territories) {
    const p = data?.[t.id];
    if (p && ok(p.x) && ok(p.y)) positions[t.id] = { x: p.x, y: p.y };
    else missing.push(t);
  }
  return { positions, missing };
}

// Size `box` to show an image of naturalWidth x naturalHeight as large as
// fits in maxWidth x maxHeight, keeping its shape. Children placed with
// percentages then line up with the image.
export function fitBox(box, naturalWidth, naturalHeight, maxWidth, maxHeight) {
  const scale = Math.max(0.05, Math.min(maxWidth / naturalWidth, maxHeight / naturalHeight));
  box.style.width = `${Math.floor(naturalWidth * scale)}px`;
  box.style.height = `${Math.floor(naturalHeight * scale)}px`;
}

// Save `data` as a JSON file through the browser's normal download.
export function downloadJson(filename, data) {
  const blob = new Blob([JSON.stringify(data, null, 1) + "\n"], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}

// Load an image, resolving with it once it has loaded.
export function loadImage(img, src) {
  return new Promise((resolve, reject) => {
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`couldn't load the map image ${src}`));
    img.src = src;
  });
}
