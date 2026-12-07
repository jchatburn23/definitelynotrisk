// The calibration page (calibrate.html): click each territory in turn, then
// save the positions as web/map.json through scripts/serve_local.py.
//
// Positions are fractions of the image's width and height, from 0 to 1, so
// they stay right at any size. Territory names and their order come from the
// engine (bridge.territories()); none are written here.

import { MAP_IMAGE, fitBox, loadImage, loadPositions, startPython } from "./common.js";

const SAME_SPOT = 0.01; // the server refuses two dots closer than this (scripts/serve_local.py)
const DOUBLE_CLICK_MS = 400;

const $ = (id) => document.getElementById(id);
const mapBox = $("map");
const img = $("map-image");
let territories = null; // [{id, name, continent}] in index order, from the engine
let clicks = []; // [{x, y}] for territories[0], territories[1], ...
let saved = true; // nothing to lose yet
let lastClick = { time: 0, x: -1, y: -1 };

function setStatus(text, kind = "") {
  $("status").textContent = text;
  $("status").className = kind;
}

// ---- Fitting the map to the window ------------------------------------------

function fit() {
  if (!img.naturalWidth) return;
  const top = $("map").getBoundingClientRect().top + window.scrollY;
  fitBox(mapBox, img.naturalWidth, img.naturalHeight, window.innerWidth - 32, window.innerHeight - top - 12);
}
window.addEventListener("resize", fit);

// ---- Showing progress -------------------------------------------------------

function render() {
  const dots = clicks.map((p, i) => {
    const dot = document.createElement("div");
    dot.className = i === clicks.length - 1 ? "dot last" : "dot";
    dot.style.left = `${p.x * 100}%`;
    dot.style.top = `${p.y * 100}%`;
    const label = document.createElement("span");
    label.textContent = territories[i].name;
    dot.append(label);
    return dot;
  });
  $("dots").replaceChildren(...dots);

  const done = territories !== null && clicks.length === territories.length;
  if (territories === null) {
    $("prompt").textContent = "Loading the territory names from the engine…";
  } else if (done) {
    $("prompt").innerHTML = "<strong>All 42 placed.</strong> Check the dots, then save.";
  } else {
    const t = territories[clicks.length];
    $("prompt").replaceChildren();
    const name = document.createElement("strong");
    name.textContent = t.name;
    const where = document.createElement("span");
    where.className = "where";
    where.textContent = ` (${t.continent}): ${clicks.length + 1} of ${territories.length}`;
    $("prompt").append("Click ", name, where);
  }
  mapBox.classList.toggle("waiting", territories === null);
  mapBox.classList.toggle("full", done);
  $("undo").disabled = clicks.length === 0;
  $("restart").disabled = clicks.length === 0;
  $("save").disabled = !done || saved;
}

// ---- Clicking ---------------------------------------------------------------

mapBox.addEventListener("click", (event) => {
  if (territories === null || clicks.length === territories.length || !img.naturalWidth) return;
  const rect = img.getBoundingClientRect();
  const x = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
  const y = Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height));

  // The second click of a double click lands on the same spot: ignore it.
  const now = performance.now();
  if (now - lastClick.time < DOUBLE_CLICK_MS && Math.hypot(x - lastClick.x, y - lastClick.y) < SAME_SPOT) return;
  lastClick = { time: now, x, y };

  clicks.push({ x, y });
  saved = false;
  render();
  const i = clicks.length - 1;
  const near = clicks.findIndex((p, j) => j !== i && Math.hypot(p.x - x, p.y - y) < SAME_SPOT);
  if (near !== -1) {
    setStatus(`${territories[i].name} is on top of ${territories[near].name}'s dot. Press Undo if that was a slip.`, "warn");
  } else if (clicks.length === territories.length) {
    setStatus("Every territory has a dot. Press Save map.json to keep them.", "ok");
  } else {
    setStatus("Click the middle of each territory, where its marker should go.");
  }
});

function undo() {
  if (clicks.length === 0) return;
  const removed = territories[clicks.length - 1].name;
  clicks.pop();
  saved = false;
  render();
  setStatus(`Removed ${removed}. Click it again.`);
}

$("undo").addEventListener("click", undo);
document.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "z") {
    event.preventDefault();
    undo();
  }
});

$("restart").addEventListener("click", () => {
  if (!confirm("Remove every dot and start again from the first territory?")) return;
  clicks = [];
  saved = false;
  render();
  setStatus("Started again. Click the middle of each territory, where its marker should go.");
});

$("names").addEventListener("change", () => mapBox.classList.toggle("no-names", !$("names").checked));

// ---- Saving -----------------------------------------------------------------

$("save").addEventListener("click", async () => {
  const body = {};
  territories.forEach((t, i) => (body[t.id] = { x: clicks[i].x, y: clicks[i].y }));
  $("save").disabled = true;
  setStatus("Saving…");
  try {
    const response = await fetch("/save-map-json", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    let reply = {};
    try {
      reply = await response.json();
    } catch {
      // Not our server: python -m http.server answers a POST with an HTML error page.
    }
    if (response.ok && reply.ok) {
      saved = true;
      setStatus(`Saved all ${reply.saved} positions to web/map.json. Commit it when you're happy with it.`, "ok");
    } else if (reply.error) {
      setStatus(`Not saved: ${reply.error}`, "error");
    } else {
      setStatus("Not saved: saving needs the local server. Start it with: python scripts/serve_local.py", "error");
    }
  } catch (err) {
    setStatus(`Not saved: ${err.message}. Is python scripts/serve_local.py still running?`, "error");
  }
  render();
});

window.addEventListener("beforeunload", (event) => {
  if (!saved && clicks.length > 0) event.preventDefault(); // asks before losing unsaved dots
});

// ---- Starting up ------------------------------------------------------------

async function start() {
  render();
  try {
    await loadImage(img, MAP_IMAGE);
    fit();
  } catch (err) {
    setStatus(
      `${err.message}. Start the page with python scripts/serve_local.py, ` +
        "and make sure assets/private/map.png exists (see the README).",
      "error"
    );
    return;
  }
  let list;
  try {
    const python = await startPython((text) => ($("prompt").textContent = text));
    list = JSON.parse(python.bridge.territories());
  } catch (err) {
    console.error(err);
    setStatus(`Couldn't load the territory names: ${err.message}`, "error");
    $("prompt").textContent = "";
    return;
  }
  const { positions, missing } = await loadPositions(list);
  territories = list; // only now are clicks accepted
  if (missing.length === 0) {
    clicks = territories.map((t) => positions[t.id]);
    setStatus("Showing the positions saved in map.json. Undo to redo the last ones, or Start again.", "ok");
  } else {
    setStatus("Click the middle of each territory, where its marker should go.");
  }
  render();
}

start();
