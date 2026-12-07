// Page logic for index.html (milestone M3).
//
// Python plays one 6-player game of RandomBots through Pyodide (web/bridge.py
// drives the engine), recording the board at the end of every round. This
// page then replays those frames on the map: a marker on each territory,
// placed from map.json, shows the owner's colour and the armies there.
//
// No game rules live here (CLAUDE.md ground rule 1), and no map data either:
// territory names come from the engine and positions from map.json.

import { MAP_IMAGE, fitBox, loadImage, loadPositions, pause, startPython } from "./common.js";

const SPEED_FIRST_SEED = 0; // the same batch as scripts/seed_result.py
const SPEED_GAMES = 20;
const NUM_SEATS = 6;
const COLOURS = ["#d1495b", "#2e86de", "#3aa655", "#e0a526", "#8e5cc8", "#4a4f57"];
const TEXT_COLOURS = ["#fff", "#fff", "#fff", "#1d232b", "#fff", "#fff"]; // readable on each colour

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const checkMode = params.get("check") === "1"; // for scripts/check_browser.py: speed test, then log the result

let python = null; // { pyodide, bridge, manifest, versions } once loaded
let territories = []; // [{id, name, continent}] in index order, from the engine
let markers = []; // one element per territory, or [] when the map isn't shown
let game = null; // { seed, frames, result, seconds } for the game being replayed
let frameIndex = 0;
let playing = false;
let timer = null;
let busy = false;
let lastJson = { result: null, speed: null };

function wholeNumber(text, fallback) {
  const n = Number(text);
  return text !== null && text !== "" && Number.isInteger(n) && n >= 0 ? n : fallback;
}

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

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

function showNotice(...content) {
  $("notice").replaceChildren(...content);
  $("notice").hidden = false;
}

// ---- The map ----------------------------------------------------------------

async function setUpMap() {
  const { positions, missing } = await loadPositions(territories);
  if (missing.length > 0) {
    const link = document.createElement("a");
    link.href = "calibrate.html";
    link.textContent = "calibration page";
    const what =
      missing.length === territories.length
        ? "The map isn't calibrated yet: map.json is empty."
        : `map.json has no position for ${missing.length} territories (${missing
            .slice(0, 3)
            .map((t) => t.name)
            .join(", ")}${missing.length > 3 ? "…" : ""}).`;
    showNotice(`${what} Open the `, link, " and click each territory to place the markers. The game still plays below.");
    return;
  }
  const img = $("map-image");
  try {
    await loadImage(img, MAP_IMAGE);
  } catch (err) {
    showNotice(
      `${err.message}. Start the page with python scripts/serve_local.py, which serves the private ` +
        "screenshot assets/private/map.png. The game still plays below."
    );
    return;
  }
  markers = territories.map((t) => {
    const marker = document.createElement("div");
    marker.className = "marker";
    marker.style.left = `${positions[t.id].x * 100}%`;
    marker.style.top = `${positions[t.id].y * 100}%`;
    return marker;
  });
  $("markers").replaceChildren(...markers);
  $("map").hidden = false;
  fit();
}

function fit() {
  const img = $("map-image");
  if ($("map").hidden || !img.naturalWidth) return;
  const maxHeight = Math.max(320, window.innerHeight - 150);
  fitBox($("map"), img.naturalWidth, img.naturalHeight, $("map-column").clientWidth, maxHeight);
}
window.addEventListener("resize", fit);

// ---- Players panel -----------------------------------------------------------

function setUpPlayers() {
  const rows = [];
  for (let seat = 0; seat < NUM_SEATS; seat++) {
    const row = document.createElement("div");
    row.className = "player";
    row.id = `player-${seat}`;
    const name = document.createElement("span");
    name.className = "name";
    name.append(playerLabel(seat));
    const stats = document.createElement("span");
    stats.className = "stats";
    row.append(name, stats);
    rows.push(row);
  }
  $("players").replaceChildren(...rows);
}

function showPlayers(frame) {
  frame.territories.forEach((count, seat) => {
    const row = $(`player-${seat}`);
    row.classList.toggle("out", count === 0);
    row.querySelector(".stats").textContent =
      count === 0 ? "Knocked out" : `${count} territories, ${fmt(frame.armies[seat])} armies`;
  });
}

// ---- Replaying ---------------------------------------------------------------

function showFrame(i) {
  frameIndex = i;
  const frame = game.frames[i];
  const before = i > 0 ? game.frames[i - 1] : null;
  markers.forEach((marker, t) => {
    const owner = frame.owners[t];
    const armies = frame.territory_armies[t];
    marker.style.background = COLOURS[owner];
    marker.style.color = TEXT_COLOURS[owner];
    marker.textContent = armies;
    marker.title = `${territories[t].name}: Player ${owner}, ${armies} ${armies === 1 ? "army" : "armies"}`;
    marker.classList.toggle("captured", before !== null && before.owners[t] !== owner);
  });
  showPlayers(frame);
  const last = game.frames.length - 1;
  $("round-slider").value = i;
  $("round-label").textContent = i === 0 ? "Start" : `Round ${frame.round} of ${game.frames[last].round}`;
  $("result").hidden = i !== last;
}

function speed() {
  return Number($("speed").value);
}

function setPlaying(on) {
  playing = on && game !== null;
  $("play").textContent = playing ? "Pause" : "Play";
  clearTimeout(timer);
  if (playing) timer = setTimeout(tick, 1000 / speed());
}

function tick() {
  if (!playing) return;
  const last = game.frames.length - 1;
  if (frameIndex < last) showFrame(frameIndex + 1);
  if (frameIndex >= last) {
    setPlaying(false);
    const r = game.result;
    setStatus(
      r.winner === null
        ? `Game ${game.seed} ended in a draw after ${r.rounds} rounds.`
        : `Game ${game.seed} over: Player ${r.winner} took every territory in round ${r.rounds}.`
    );
    return;
  }
  timer = setTimeout(tick, 1000 / speed());
}

$("play").addEventListener("click", () => {
  if (!game) return;
  if (!playing && frameIndex === game.frames.length - 1) showFrame(0); // play again from the start
  setPlaying(!playing);
  if (playing) setStatus(`Replaying game ${game.seed}…`);
});

$("round-slider").addEventListener("input", () => {
  setPlaying(false);
  showFrame(Number($("round-slider").value));
});

$("speed").addEventListener("input", () => {
  $("speed-label").textContent = `${speed()} rounds/s`;
  if (playing) setPlaying(true); // restart the timer at the new speed
});

// ---- Playing a game in Python ------------------------------------------------

async function computeGame(seed) {
  setStatus(`Python is playing game ${seed}…`);
  const g = python.bridge.RandomGame(seed);
  try {
    const frames = [JSON.parse(g.start_frame())];
    while (!g.over()) {
      frames.push(JSON.parse(g.play_round()));
      if (frames.length % 10 === 0) {
        setStatus(`Python is playing game ${seed}: round ${frames.length - 1}…`);
        await pause(0); // let the page redraw
      }
    }
    return { seed, frames, result: JSON.parse(g.result()), seconds: g.seconds };
  } finally {
    g.destroy(); // free the Python object
  }
}

function startReplay() {
  const last = game.frames.length - 1;
  $("round-slider").max = last;
  $("round-slider").disabled = false;
  showResult(game.result, game.seconds);
  showFrame(0);
}

function showResult(result, seconds) {
  const won = result.winner !== null;
  $("headline").replaceChildren(...(won ? [playerLabel(result.winner), " wins"] : ["A draw: the round limit was reached"]));
  // No moves per second here: the first game also builds the dice tables, so
  // the speed test is the fair measure.
  $("length").textContent =
    `${result.rounds} rounds, ${fmt(result.turns)} turns and ${fmt(result.moves)} moves, ` +
    `played in ${seconds.toFixed(2)} s of Python time.`;
  $("order").replaceChildren(
    ...result.finishing_order.map((seat) => {
      const li = document.createElement("li");
      li.append(playerLabel(seat));
      return li;
    })
  );
  $("check-cmd").textContent = `python scripts/seed_result.py ${result.seed}`;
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
  const speedResult = { games: SPEED_GAMES, moves, seconds, moves_per_second: Math.round(moves / seconds), results };
  const line = document.createElement("p");
  line.className = "big";
  line.textContent = `${fmt(speedResult.moves_per_second)} moves per second`;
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
  return speedResult;
}

function showJson(result, speedResult) {
  lastJson = {
    result: result ?? lastJson.result,
    speed: speedResult ?? lastJson.speed,
  };
  $("result-json").textContent = JSON.stringify({ ...lastJson, versions: python.versions });
}

// ---- Buttons ----------------------------------------------------------------

async function run(task) {
  if (busy) return;
  busy = true;
  $("new-game").disabled = $("speed-test").disabled = $("play").disabled = true;
  try {
    await task();
    document.body.dataset.state = "done"; // lets an automated check know the page has finished
  } catch (err) {
    console.error(`PAGE_ERROR ${err.message}`); // read by scripts/check_browser.py
    setStatus(`Something went wrong: ${err.message}`, true);
    document.body.dataset.state = "error";
  } finally {
    busy = false;
    $("new-game").disabled = $("speed-test").disabled = python === null;
    $("play").disabled = game === null;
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

$("new-game").addEventListener("click", () =>
  run(async () => {
    setPlaying(false);
    game = await computeGame(seedFromBox());
    showJson(game.result, null);
    startReplay();
    setStatus(`Replaying game ${game.seed}…`);
    setPlaying(true);
  })
);

$("speed-test").addEventListener("click", () =>
  run(async () => {
    setPlaying(false);
    showJson(null, await speedTest());
    setStatus("Speed test done.");
  })
);

// ---- Starting up --------------------------------------------------------------

$("seed").value = wholeNumber(params.get("seed"), 0);
run(async () => {
  python = await startPython(setStatus);
  territories = JSON.parse(python.bridge.territories());
  const m = python.manifest;
  const built = m.built ? ` on ${m.built.replace("T", " ").replace("+00:00", " UTC")}` : "";
  $("versions").textContent =
    `Pyodide ${python.versions.pyodide}, Python ${python.versions.python}, numpy ${python.versions.numpy}. ` +
    `${m.files.length} engine and bot files from commit ${m.commit ?? "unknown"}, built${built}.`;
  setUpPlayers();
  await setUpMap();

  game = await computeGame(seedFromBox());
  showJson(game.result, null);
  startReplay();
  if (checkMode) {
    showFrame(game.frames.length - 1);
    showJson(null, await speedTest());
    setStatus("Done (check mode).");
    console.log(`RESULT_JSON ${$("result-json").textContent}`); // read by scripts/check_browser.py
  } else {
    setStatus(`Replaying game ${game.seed}…`);
    setPlaying(true);
  }
});
