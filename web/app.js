// Page logic for index.html (milestone M3, step 1).
//
// Loads Pyodide from the jsDelivr CDN, copies the engine and bots from web/py/
// (made by scripts/build_web.py) into Pyodide's file system, then plays one
// 6-player game of RandomBots round by round and shows the result.
//
// No game rules live here (CLAUDE.md ground rule 1). Every move is made by
// Python: web/bridge.py drives the engine and returns plain JSON to show.

const PYODIDE_VERSION = "314.0.8"; // pinned: Python 3.14.2, numpy 2.4.6
const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const APP_DIR = "/home/pyodide/app"; // where the Python files go inside Pyodide
const SPEED_FIRST_SEED = 0; // the same batch as scripts/seed_result.py
const SPEED_GAMES = 20;
const NUM_SEATS = 6;
const COLOURS = ["#d1495b", "#2e86de", "#3aa655", "#e0a526", "#8e5cc8", "#4a4f57"];

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const delayMs = wholeNumber(params.get("delay"), 20); // pause between rounds, so you can watch
let python = null; // { pyodide, bridge, manifest, versions } once loaded
let busy = false;

function wholeNumber(text, fallback) {
  const n = Number(text);
  return text !== null && text !== "" && Number.isInteger(n) && n >= 0 ? n : fallback;
}

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const fmt = (n) => n.toLocaleString("en-GB");

function swatch(seat) {
  const s = document.createElement("span");
  s.className = "swatch";
  s.style.background = COLOURS[seat];
  return s;
}

function playerLabel(seat) {
  const span = document.createElement("span");
  span.append(swatch(seat), `Player ${seat}`);
  return span;
}

// ---- Loading Python ------------------------------------------------------

async function fetchOk(url) {
  const response = await fetch(url, { cache: "no-cache" }); // pick up rebuilds
  if (!response.ok) throw new Error(`couldn't load ${url} (HTTP ${response.status})`);
  return response;
}

async function copyIntoPyodide(pyodide, url, path) {
  const bytes = new Uint8Array(await (await fetchOk(url)).arrayBuffer());
  pyodide.FS.mkdirTree(path.slice(0, path.lastIndexOf("/")));
  pyodide.FS.writeFile(path, bytes);
}

async function startPython() {
  if (location.protocol === "file:") {
    throw new Error("open this page through a web server, not as a file: see the comment at the top of index.html");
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

  const built = manifest.built ? ` on ${manifest.built.replace("T", " ").replace("+00:00", " UTC")}` : "";
  $("versions").textContent =
    `Pyodide ${versions.pyodide}, Python ${versions.python}, numpy ${versions.numpy}. ` +
    `${manifest.files.length} engine and bot files from commit ${manifest.commit ?? "unknown"}, built${built}.`;
  return { pyodide, bridge, manifest, versions };
}

// ---- The rounds table -----------------------------------------------------

function setUpTable() {
  const head = $("table-head");
  head.querySelectorAll(".seat").forEach((th) => th.remove());
  for (let seat = 0; seat < NUM_SEATS; seat++) {
    const th = document.createElement("th");
    th.className = "seat";
    th.append(swatch(seat), `P${seat}`);
    head.append(th);
  }
  $("rounds").replaceChildren();
}

function addRow(row) {
  const tr = document.createElement("tr");
  const cells = [row.round, row.players_left];
  for (const value of cells) {
    const td = document.createElement("td");
    td.textContent = value;
    tr.append(td);
  }
  row.territories.forEach((count, seat) => {
    const td = document.createElement("td");
    td.textContent = count > 0 ? count : "–";
    if (count === 0) td.className = "out";
    td.title = `Player ${seat}: ${count} territories, ${row.armies[seat]} armies`;
    tr.append(td);
  });
  if (row.over) tr.className = "last";
  $("rounds").append(tr);
  const box = $("table-box");
  box.scrollTop = box.scrollHeight;
}

// ---- Playing --------------------------------------------------------------

async function playGame(seed) {
  setUpTable();
  $("result").hidden = true;
  setStatus(`Playing game ${seed}…`);
  const game = python.bridge.RandomGame(seed);
  try {
    for (;;) {
      const row = JSON.parse(game.play_round());
      addRow(row);
      if (row.over) break;
      setStatus(`Playing game ${seed}: round ${row.round} done, ${row.players_left} players left…`);
      await pause(delayMs);
    }
    const result = JSON.parse(game.result());
    showResult(result, game.seconds);
    return result;
  } finally {
    game.destroy(); // free the Python object
  }
}

function showResult(result, seconds) {
  const won = result.winner !== null;
  $("headline").replaceChildren(
    ...(won ? [playerLabel(result.winner), " wins"] : [`A draw: the round limit was reached`])
  );
  // No moves per second here: the first game also builds the dice tables, so
  // the speed test below is the fair measure.
  $("length").textContent =
    `${result.rounds} rounds, ${fmt(result.turns)} turns and ${fmt(result.moves)} moves, ` +
    `in ${seconds.toFixed(2)} s of Python time.`;
  $("order").replaceChildren(
    ...result.finishing_order.map((seat) => {
      const li = document.createElement("li");
      li.append(playerLabel(seat));
      return li;
    })
  );
  $("check-cmd").textContent = `python scripts/seed_result.py ${result.seed}`;
  $("result").hidden = false;
}

async function speedTest() {
  let moves = 0;
  let seconds = 0;
  const results = [];
  for (let i = 0; i < SPEED_GAMES; i++) {
    setStatus(`Speed test: game ${i + 1} of ${SPEED_GAMES}…`);
    await pause(0); // let the page redraw between games
    const r = JSON.parse(python.bridge.speed_test(SPEED_FIRST_SEED + i, 1));
    moves += r.moves;
    seconds += r.seconds;
    results.push(...r.results);
  }
  const speed = { games: SPEED_GAMES, moves, seconds, moves_per_second: Math.round(moves / seconds), results };
  const line = document.createElement("p");
  line.className = "big";
  line.textContent = `${fmt(speed.moves_per_second)} moves per second`;
  const detail = document.createElement("p");
  detail.className = "muted";
  const cmd = document.createElement("code");
  cmd.textContent = "python scripts/seed_result.py";
  detail.append(
    `${SPEED_GAMES} games (seeds ${SPEED_FIRST_SEED} to ${SPEED_FIRST_SEED + SPEED_GAMES - 1}): ` +
      `${fmt(moves)} moves in ${seconds.toFixed(2)} s of Python time. The same games on a computer: `,
    cmd
  );
  $("speed-result").replaceChildren(line, detail);
  return speed;
}

function showJson(result, speed) {
  const previous = $("result-json").textContent ? JSON.parse($("result-json").textContent) : {};
  const payload = {
    result: result ?? previous.result ?? null,
    speed: speed ?? previous.speed ?? null,
    versions: python.versions,
  };
  $("result-json").textContent = JSON.stringify(payload);
}

async function run(task) {
  if (busy) return;
  busy = true;
  $("play").disabled = $("speed").disabled = true;
  try {
    await task();
    document.body.dataset.state = "done"; // lets an automated check know the page has finished
  } catch (err) {
    console.error(`PAGE_ERROR ${err.message}`); // read by scripts/check_browser.py
    setStatus(`Something went wrong: ${err.message}`, true);
    document.body.dataset.state = "error";
  } finally {
    busy = false;
    $("play").disabled = $("speed").disabled = python === null;
  }
}

function seedFromBox() {
  const seed = wholeNumber($("seed").value, null);
  if (seed === null) throw new Error("the seed must be a whole number, 0 or more");
  const url = new URL(location.href);
  url.searchParams.set("seed", seed);
  history.replaceState(null, "", url);
  return seed;
}

$("play").addEventListener("click", () =>
  run(async () => {
    const result = await playGame(seedFromBox());
    showJson(result, null);
    setStatus("Done.");
  })
);

$("speed").addEventListener("click", () =>
  run(async () => {
    showJson(null, await speedTest());
    setStatus("Done.");
  })
);

// On opening: load Python, play the game for ?seed= (default 0), then time the batch.
$("seed").value = wholeNumber(params.get("seed"), 0);
run(async () => {
  python = await startPython();
  const result = await playGame(seedFromBox());
  showJson(result, null);
  const speed = await speedTest();
  showJson(result, speed);
  setStatus("Done. Change the seed and press Play for another game.");
  console.log(`RESULT_JSON ${$("result-json").textContent}`); // read by scripts/check_browser.py
});
