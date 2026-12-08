// Page logic for index.html (milestone M3): you against five AI bots
// (RandomBots, or GreedyBots, HeuristicBots or mixed personalities from the
// Bots menu, ?bots=greedy, ?bots=heuristic or ?bots=mixed). With mixed
// personalities each bot is labelled with its own, like "Bot 2 (Turtle)".
//
// For people playing there are also animations (losses floating up, capture
// flashes, knockout banners; the Animations box turns them off), a player
// panel sorted by strength, a hint showing where a card set's +2 would go,
// and an outline in the holder's colour around every continent someone holds
// whole, labelled like "+5 Bot 4". They only show what the view and the
// events say: no rules, no game changes.
//
// web/bridge.py's HumanGame, running in Python through Pyodide, holds the
// game. This file shows its views on the map and sends your moves to it as
// JSON; the engine checks and applies them. No game rule lives here
// (CLAUDE.md ground rule 1): what you may click, which attacks you can make
// and how many armies may move all come from the view's "legal" part. No map
// data either: names come from the engine and positions from map.json.

import { MAP_IMAGE, downloadJson, fitBox, loadImage, loadPositions, pause, startPython } from "./common.js";

const SPEED_FIRST_SEED = 0; // the same batch as scripts/seed_result.py
const SPEED_GAMES = 20;
// You are always red; the bots take the other colours in seat order.
const COLOURS = ["#d1495b", "#2e86de", "#3aa655", "#e0a526", "#8e5cc8", "#4a4f57"];
const TEXT_COLOURS = ["#fff", "#fff", "#fff", "#1d232b", "#fff", "#fff"]; // readable on each colour
const SYMBOLS = { infantry: "I", cavalry: "C", artillery: "A", wild: "★" };
const LOG_ROWS = 400; // the page keeps the newest lines; the downloaded log has every move
const PLAIN_MAP_SIZE = [800, 533]; // the calibrated screenshot's shape, for a plain board if it won't load
const FADE_MS = 1800; // a knocked-out player's row fades this long (matches index.html)
const EFFECT_LIMIT = 40; // the most floating numbers and flashes on the map at once
// Continent outlines, measured in marker radii. A marker's radius is about
// 1.52% of the map's width (index.html: 2.1em at 1.45cqw), and big stacks grow
// to 1.4 times that (markerScale).
const MARKER_RADIUS = 0.0152; // of the map's width
const BIGGEST_MARKER = 1.4;
const OUTLINE_RADIUS = 2.0; // the outline runs this far from the continent's markers ...
const OUTLINE_WIDTH = 0.3; // ... and is this thick
const RING_GAP = 0.25; // the fallback rings sit this far outside each marker
const SVG = "http://www.w3.org/2000/svg";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const checkMode = params.get("check") === "1"; // for scripts/check_browser.py

let python = null; // { pyodide, bridge, manifest, versions } once loaded
let territories = []; // [{id, name, continent}] in index order, from the engine
let markers = []; // one element per territory, or [] when the map can't be shown
let mapSize = PLAIN_MAP_SIZE;
let humanSeat = 0;
let game = null; // the HumanGame (a Python object)
let view = null; // its latest view
let sel = { source: null, target: null }; // what you've picked on the map
let commit = null; // troops to commit to a blitz (null: all of them)
let amount = null; // armies to move in or fortify with (null: the most)
let lastBattle = null; // your last attack, to show its dice or losses
let recent = new Set(); // territories the last move touched
let captured = new Set(); // territories the last move captured
let hovered = null; // the territory under the mouse
let loopToken = 0; // bumped to stop the bots' loop
let fastForward = false; // play the bots with no delay (after you're knocked out)
let outSince = new Map(); // seat -> when their knockout was shown, so their row can fade
let hintKey = null; // the card set under the mouse, as "card,card,card"
let points = []; // each territory's marker centre in map-image pixels, or [] with no map
let outlineModes = {}; // continent id -> "outline", or "rings" where an outline would cover another continent's marker
const winCache = new Map();

// ---- Small helpers -----------------------------------------------------------------

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "style") node.style.cssText = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key.includes("-")) node.setAttribute(key, value);
    else node[key] = value;
  }
  node.append(...children.filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

function wholeNumber(text, fallback) {
  const n = Number(text);
  return text !== null && text !== "" && Number.isInteger(n) && n >= 0 ? n : fallback;
}

function setStatus(text, kind = "") {
  $("status").textContent = text;
  $("status").className = kind;
}

function fail(err) {
  const lines = String(err.message).trim().split("\n");
  // scripts/check_browser.py reads Chrome's log line by line, so it gets the
  // line that says what went wrong (a Python error's last line), then the rest.
  console.error(`PAGE_ERROR ${lines[lines.length - 1]}`);
  if (lines.length > 1) console.error(err.message);
  setStatus(`Something went wrong: ${lines[lines.length - 1]}`, "error");
  document.body.dataset.state = "error";
}

const fmt = (n) => n.toLocaleString("en-GB");
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
const tname = (t) => territories[t].name;
const strong = (text) => el("strong", {}, String(text));

function pct(p) {
  if (p >= 1) return "100%";
  if (p <= 0) return "0%";
  const v = p * 100;
  return v > 99 || v < 1 ? `${v.toFixed(1)}%` : `${Math.round(v)}%`;
}

function colourIndex(seat) {
  if (seat === humanSeat) return 0;
  return seat < humanSeat ? seat + 1 : seat;
}
const colourOf = (seat) => COLOURS[colourIndex(seat)];

function swatch(seat) {
  return el("span", { class: "swatch", style: `background:${colourOf(seat)}` });
}

// A player's colour and name, with an AI badge on every bot (ground rule 7).
function playerTag(seat) {
  const p = view.players[seat];
  return el("span", {}, swatch(seat), p.name, p.ai ? el("span", { class: "ai-badge", title: `An AI bot (${p.bot})` }, "AI") : null);
}

// A bot's name in plain text, saying it's an AI: "Bot 3 (AI)" or
// "Bot 2 (Turtle, AI)".
function aiName(seat) {
  const p = view.players[seat];
  return p.style ? `${p.short} (${p.style}, AI)` : `${p.name} (AI)`;
}

function showNotice(...content) {
  $("notice").replaceChildren(...content);
  $("notice").hidden = false;
}

const autoplayOn = () => $("autoplay").checked;
const canAct = () => view !== null && view.your_turn && !autoplayOn();
const botDelay = () => Number($("bot-delay").value);
const animationsOn = () => $("animations").checked;

// ---- The map --------------------------------------------------------------------------

async function setUpMap() {
  const { positions, missing } = await loadPositions(territories);
  if (missing.length > 0) {
    const link = el("a", { href: "calibrate.html" }, "calibration page");
    const what =
      missing.length === territories.length
        ? "The map isn't calibrated yet: map.json is empty."
        : `map.json has no position for ${missing.length} territories.`;
    showNotice(`${what} Open the `, link, " and click each territory to place the markers.");
    return;
  }
  const img = $("map-image");
  try {
    await loadImage(img, MAP_IMAGE);
    mapSize = [img.naturalWidth, img.naturalHeight];
  } catch (err) {
    img.hidden = true; // play on a plain board instead
    showNotice(
      `${err.message}, so the markers are on a plain background. Start the page with ` +
        "python scripts/serve_local.py to see the map picture."
    );
  }
  markers = territories.map((t, i) =>
    el("div", {
      class: "marker",
      style: `left:${positions[t.id].x * 100}%;top:${positions[t.id].y * 100}%`,
      onclick: () => clickTerritory(i),
      onmouseenter: () => {
        hovered = i;
        renderTooltip();
      },
      onmouseleave: () => {
        hovered = null;
        $("tooltip").hidden = true;
      },
    })
  );
  $("markers").replaceChildren(...markers);
  points = territories.map((t) => [positions[t.id].x * mapSize[0], positions[t.id].y * mapSize[1]]);
  $("outlines").setAttribute("viewBox", `0 0 ${mapSize[0]} ${mapSize[1]}`);
  $("map").hidden = false;
  fit();
}

function fit() {
  if ($("map").hidden) return;
  const maxHeight = Math.max(320, window.innerHeight - 130);
  fitBox($("map"), mapSize[0], mapSize[1], $("map-column").clientWidth, maxHeight);
}
window.addEventListener("resize", fit);

// What you can click now, from the view's legal moves.
function clickable() {
  const pickable = new Set();
  const targets = new Set();
  if (!canAct()) return { pickable, targets };
  const legal = view.legal;
  if (view.phase === "reinforce") legal.territories.forEach((t) => pickable.add(t));
  if (view.phase === "attack") {
    for (const a of legal.attacks) {
      pickable.add(a.source);
      if (a.source === sel.source) targets.add(a.target);
    }
  }
  if (view.phase === "fortify") {
    for (const m of legal.moves) {
      pickable.add(m.source);
      if (m.source === sel.source) m.targets.forEach((t) => targets.add(t));
    }
  }
  return { pickable, targets };
}

function clickTerritory(t) {
  if (!canAct()) return;
  const { pickable, targets } = clickable();
  if (targets.has(t)) {
    sel.target = t;
  } else if (pickable.has(t)) {
    const unpick = sel.source === t && view.phase !== "reinforce";
    sel = { source: unpick ? null : t, target: null };
  } else {
    return;
  }
  commit = null;
  amount = null;
  render();
}

function clearSelection() {
  sel = { source: null, target: null };
  commit = null;
  amount = null;
  render();
}

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && canAct()) clearSelection();
});

// Markers grow a little with their troops, so big stacks stand out: 1 army is
// the normal size, 10 about 1.2 times, 100 about 1.35, and 200 or more 1.4.
function markerScale(armies) {
  return Math.min(1.4, 1 + 0.17 * Math.log10(Math.max(1, armies)));
}

function renderMarkers() {
  if (markers.length === 0) return;
  const { pickable, targets } = clickable();
  markers.forEach((marker, t) => {
    const owner = view.owners[t];
    marker.style.background = colourOf(owner);
    marker.style.color = TEXT_COLOURS[colourIndex(owner)];
    marker.style.setProperty("--s", markerScale(view.armies[t]).toFixed(3));
    marker.textContent = view.armies[t];
    marker.classList.toggle("pickable", pickable.has(t) && t !== sel.source);
    marker.classList.toggle("selected", t === sel.source);
    marker.classList.toggle("target", targets.has(t) && t !== sel.target);
    marker.classList.toggle("chosen", t === sel.target);
    marker.classList.toggle("recent", recent.has(t));
    marker.classList.toggle("captured", captured.has(t));
  });
  renderTooltip();
}

function renderTooltip() {
  if (hovered === null || view === null || markers.length === 0) return;
  const t = hovered;
  const owner = view.players[view.owners[t]];
  const armies = view.armies[t];
  const tip = $("tooltip");
  tip.replaceChildren(
    strong(tname(t)),
    el("span", { class: "sub" }, ` · ${territories[t].continent}`),
    el("br"),
    `${owner.ai ? aiName(view.owners[t]) : "You"} · ${plural(armies, "army", "armies")}`
  );
  tip.style.left = markers[t].style.left;
  tip.style.top = markers[t].style.top;
  tip.hidden = false;
}

// ---- Continent outlines ----------------------------------------------------------------
//
// When a player holds a whole continent, a padded outline in their colour
// goes round its markers, with a label like "+5 Bot 4". map.json only has the
// markers' centres, so the outline is the area within OUTLINE_RADIUS marker
// radii of the continent's markers and of the lines joining neighbouring
// territories inside it. If that area would reach any other continent's
// marker (at its biggest), the continent gets thick rings round its own
// markers instead. Which one each continent gets is worked out once, from
// map.json, when the map is set up (outlineModes). Who holds what comes from
// the view's "continents" (the engine).

const svgEl = (tag, attrs = {}) => {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
};

// The distance from point p to the segment from a to b.
function segmentDistance(p, a, b) {
  const [dx, dy] = [b[0] - a[0], b[1] - a[1]];
  const length2 = dx * dx + dy * dy;
  const k = length2 === 0 ? 0 : Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2));
  return Math.hypot(p[0] - a[0] - k * dx, p[1] - a[1] - k * dy);
}

// The pieces an outline is made of: each territory's centre, and the line to
// each neighbour in the same continent (each once).
function outlineShape(continent) {
  const members = new Set(continent.territories);
  const lines = [];
  for (const t of continent.territories) {
    for (const n of territories[t].neighbours) if (members.has(n) && n > t) lines.push([points[t], points[n]]);
  }
  return { dots: continent.territories.map((t) => points[t]), lines };
}

// "outline" if the padded outline keeps clear of every other continent's
// markers (at their biggest), otherwise "rings".
function outlineMode(continent) {
  const radius = MARKER_RADIUS * mapSize[0];
  const reach = (OUTLINE_RADIUS + OUTLINE_WIDTH + BIGGEST_MARKER) * radius;
  const { dots, lines } = outlineShape(continent);
  const members = new Set(continent.territories);
  for (let t = 0; t < territories.length; t++) {
    if (members.has(t)) continue;
    const p = points[t];
    if (dots.some((d) => Math.hypot(p[0] - d[0], p[1] - d[1]) < reach)) return "rings";
    if (lines.some(([a, b]) => segmentDistance(p, a, b) < reach)) return "rings";
  }
  return "outline";
}

// Draw the shape: a circle at every centre and a thick round-ended line
// along every join, all `radius` wide.
function shapeInto(group, continent, radius) {
  const { dots, lines } = outlineShape(continent);
  for (const [x, y] of dots) group.append(svgEl("circle", { cx: x, cy: y, r: radius }));
  for (const [a, b] of lines) {
    group.append(svgEl("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], "stroke-width": 2 * radius }));
  }
}

// Set up the outline layer once the map is: one hidden group per continent.
function setUpOutlines(continents) {
  const layer = $("outlines");
  layer.replaceChildren();
  outlineModes = {};
  if (points.length === 0) return;
  const radius = MARKER_RADIUS * mapSize[0];
  const defs = svgEl("defs");
  layer.append(defs);
  for (const c of continents) {
    const mode = outlineMode(c);
    outlineModes[c.id] = mode;
    const group = svgEl("g", { class: `continent ${mode}`, "data-continent": c.id, visibility: "hidden" });
    if (mode === "outline") {
      // The band between OUTLINE_RADIUS and OUTLINE_RADIUS + OUTLINE_WIDTH.
      const mask = svgEl("mask", { id: `band-${c.id}`, maskUnits: "userSpaceOnUse", x: 0, y: 0, width: mapSize[0], height: mapSize[1] });
      const outer = svgEl("g", { fill: "#fff", stroke: "#fff", "stroke-linecap": "round" });
      const inner = svgEl("g", { fill: "#000", stroke: "#000", "stroke-linecap": "round" });
      shapeInto(outer, c, (OUTLINE_RADIUS + OUTLINE_WIDTH) * radius);
      shapeInto(inner, c, OUTLINE_RADIUS * radius);
      mask.append(outer, inner);
      defs.append(mask);
      const fill = svgEl("g", { class: "area", "stroke-linecap": "round" });
      shapeInto(fill, c, OUTLINE_RADIUS * radius);
      group.append(fill, svgEl("rect", { class: "band", width: mapSize[0], height: mapSize[1], mask: `url(#band-${c.id})` }));
    }
    group.append(svgEl("g", { class: "rings" }), label(c, radius));
    layer.append(group);
  }
}

// A label like "+5 Bot 4", above the continent's markers (or below them if
// that's off the map, or would sit on another continent's marker).
function label(continent, radius) {
  const ps = continent.territories.map((t) => points[t]);
  const x = ps.reduce((sum, p) => sum + p[0], 0) / ps.length;
  const top = Math.min(...ps.map((p) => p[1]));
  const bottom = Math.max(...ps.map((p) => p[1]));
  const size = 1.3 * radius; // text height
  const gap = (OUTLINE_RADIUS + OUTLINE_WIDTH) * radius + size;
  const members = new Set(continent.territories);
  const clear = (y) =>
    y > size && y < mapSize[1] - size && points.every((p, t) => members.has(t) || Math.abs(p[0] - x) > 3 * size || Math.abs(p[1] - y) > 1.6 * size);
  const y = [top - gap, bottom + gap].find(clear) ?? Math.max(size, top - gap);
  const group = svgEl("g", { class: "label", transform: `translate(${x} ${y})` });
  group.append(svgEl("rect", { y: -0.8 * size, height: 1.6 * size, rx: 0.4 * size }), svgEl("text", { "font-size": size, "dominant-baseline": "central", "text-anchor": "middle" }));
  return group;
}

// Show who holds what, from the view.
function renderOutlines() {
  if (points.length === 0) return;
  const radius = MARKER_RADIUS * mapSize[0];
  for (const c of view.continents) {
    const group = $("outlines").querySelector(`[data-continent="${c.id}"]`);
    if (group === null) continue;
    if (c.owner === null) {
      group.setAttribute("visibility", "hidden");
      continue;
    }
    const colour = colourOf(c.owner);
    group.setAttribute("visibility", "visible");
    group.style.setProperty("--c", colour);
    group.dataset.owner = c.owner;
    const rings = group.querySelector(".rings");
    rings.replaceChildren();
    if (outlineModes[c.id] === "rings") {
      for (const t of c.territories) {
        const r = (markerScale(view.armies[t]) + RING_GAP) * radius;
        rings.append(svgEl("circle", { cx: points[t][0], cy: points[t][1], r, "stroke-width": 0.45 * radius }));
      }
    }
    const tag = group.querySelector(".label");
    const text = tag.querySelector("text");
    text.textContent = `+${c.bonus} ${view.players[c.owner].short}`;
    text.setAttribute("fill", TEXT_COLOURS[colourIndex(c.owner)]);
    const width = text.getComputedTextLength?.() || text.textContent.length * 0.6 * Number(text.getAttribute("font-size"));
    const pad = 0.5 * Number(text.getAttribute("font-size"));
    const box = tag.querySelector("rect");
    box.setAttribute("x", -width / 2 - pad);
    box.setAttribute("width", width + 2 * pad);
  }
}

// ---- The panels -------------------------------------------------------------------------

function render() {
  if (view === null) return;
  renderMarkers();
  renderOutlines();
  renderStatus();
  renderAction();
  renderHand();
  renderPlayers();
  applyHint();
}

function renderStatus() {
  if (view.over) {
    const w = view.result.winner;
    setStatus(w === null ? "Game over: a draw" : w === humanSeat ? "Game over: you win!" : `Game over: ${aiName(w)} wins`);
    return;
  }
  if (view.your_turn) {
    const todo = {
      trade: "trade cards",
      reinforce: `place ${plural(view.armies_to_place, "army", "armies")}`,
      attack: "attack, or end your attacks",
      move_in: "move armies into the territory you took",
      fortify: "fortify once, or end your turn",
    }[view.phase];
    setStatus(`Round ${view.round} · Your turn: ${todo}${autoplayOn() ? " (a bot is playing for you)" : ""}`, "yours");
    return;
  }
  const me = view.players[humanSeat];
  const who = aiName(view.current_player);
  setStatus(`Round ${view.round} · ${who} is playing…${me.out ? " You're out." : ""}`);
}

function renderAction() {
  const box = $("action");
  box.hidden = view.over;
  if (view.over) return;
  if (!view.your_turn) {
    box.classList.add("waiting");
    if (view.players[humanSeat].out) {
      box.replaceChildren(
        el("h3", {}, "You've been knocked out"),
        el("p", {}, "The bots play on to settle the finishing order."),
        el("div", { class: "row" }, el("button", { onclick: finishNow, disabled: fastForward }, "Finish the game now"))
      );
    } else {
      box.replaceChildren(
        el("h3", {}, playerTag(view.current_player), " is playing"),
        el("p", { class: "muted" }, "Bot speed (above the map) sets how fast the bots move.")
      );
    }
    return;
  }
  box.classList.remove("waiting");
  const parts = {
    trade: tradePanel,
    reinforce: reinforcePanel,
    attack: attackPanel,
    move_in: moveInPanel,
    fortify: fortifyPanel,
  }[view.phase](!canAct());
  if (autoplayOn()) {
    parts.unshift(el("p", { class: "muted" }, `A ${view.bots.autoplay} is playing your seat. Untick “Let a bot play my seat” to take over.`));
  }
  box.replaceChildren(...parts);
}

function tradePanel(off) {
  const legal = view.legal;
  const held = view.hand.length;
  let why;
  if (legal.after_knockout) {
    why =
      `You knocked a player out and took their cards, so you hold ${held}: trade until you hold fewer than ` +
      `${view.must_trade_at}. Then place the armies and carry on attacking.`;
  } else if (legal.can_skip) {
    why = "You can trade a set for more armies now, or keep your cards.";
  } else {
    why = `You hold ${held} cards, so you must trade.`;
  }
  const parts = [el("h3", {}, "Trade cards"), el("p", {}, why)];
  const byId = new Map(view.hand.map((c) => [c.id, c]));
  for (const s of legal.sets) {
    parts.push(
      el(
        "div",
        { class: "set", "data-set": s.cards.join(",") },
        ...s.cards.map((id) => cardChip(byId.get(id))),
        el("span", { class: "value" }, setValue(s)),
        el("button", { class: "primary", disabled: off, "data-do": "trade", "data-cards": s.cards.join(","), onclick: () => play({ type: "trade", cards: s.cards }) }, "Trade")
      )
    );
  }
  if (legal.can_skip) {
    parts.push(el("div", { class: "row" }, el("button", { disabled: off, "data-do": "skip_trade", onclick: () => play({ type: "skip_trade" }) }, "Don't trade")));
  }
  return parts;
}

function reinforcePanel(off) {
  const left = view.armies_to_place;
  const parts = [
    el("h3", {}, "Place armies"),
    el("p", {}, "You have ", strong(left), ` ${left === 1 ? "army" : "armies"} to place. Click one of your territories.`),
  ];
  if (sel.source !== null) {
    const t = sel.source;
    const place = (n) => play({ type: "place", territory: t, armies: n });
    const row = el("div", { class: "row" }, "On ", strong(tname(t)), ` (${view.armies[t]}):`);
    for (const n of [1, 5]) if (n < left) row.append(el("button", { disabled: off, "data-do": "place", "data-armies": n, onclick: () => place(n) }, `+${n}`));
    row.append(el("button", { class: "primary", disabled: off, "data-do": "place", "data-armies": left, onclick: () => place(left) }, `All ${left}`));
    parts.push(row);
  }
  return parts;
}

function attackOption(source, target) {
  return view.legal.attacks.find((a) => a.source === source && a.target === target) ?? null;
}

// The blitz win chance for committing `c` troops: worked out by the engine
// (battle.attacker_win_chance), with the game's dice mode.
function winChance(a, c) {
  if (c === a.max_commit) return a.win_chance;
  const key = `${a.source}-${a.target}-${c}`;
  if (!winCache.has(key)) {
    const reply = JSON.parse(game.win_chance(a.source, a.target, c));
    if (!reply.ok) throw new Error(reply.error);
    winCache.set(key, reply.win_chance);
  }
  return winCache.get(key);
}

function attackPanel(off) {
  const parts = [el("h3", {}, "Attack")];
  const a = sel.target === null ? null : attackOption(sel.source, sel.target);
  if (sel.source === null) {
    parts.push(el("p", {}, "Click one of your highlighted territories, then a neighbour to attack. Or end your attacks."));
  } else if (a === null) {
    parts.push(el("p", {}, "From ", strong(tname(sel.source)), ` (${view.armies[sel.source]}): click a highlighted neighbour.`));
  } else {
    parts.push(
      el(
        "p",
        {},
        strong(tname(a.source)),
        ` (${view.armies[a.source]}) → `,
        strong(tname(a.target)),
        ` (${a.defenders}, `,
        playerTag(a.defender),
        ")"
      )
    );
    const c = Math.min(commit ?? a.max_commit, a.max_commit);
    const chance = el("span", { class: "chance" }, pct(winChance(a, c)));
    const label = el("span", { class: "readout" }, `${c} of ${a.max_commit}`);
    const blitz = el("button", { class: "primary", disabled: off, "data-do": "blitz" }, `Blitz with ${c}`);
    blitz.onclick = () =>
      play({ type: "attack", source: a.source, target: a.target, blitz: true, commit: Math.min(commit ?? a.max_commit, a.max_commit) });
    const slider = el("input", {
      type: "range",
      min: 1,
      max: a.max_commit,
      value: c,
      disabled: off || a.max_commit === 1,
      "aria-label": "Troops to commit",
      "data-do": "commit",
      oninput: (e) => {
        commit = Number(e.target.value);
        label.textContent = `${commit} of ${a.max_commit}`;
        chance.textContent = pct(winChance(a, commit));
        blitz.textContent = `Blitz with ${commit}`;
      },
    });
    parts.push(el("div", { class: "row" }, "Troops", slider, label));
    parts.push(el("div", { class: "row" }, blitz, "Win chance ", chance));
    parts.push(
      el(
        "p",
        { class: "credit" },
        view.dice_mode === "balanced"
          ? "Blitz uses Balanced Blitz, SMG Studio's method, used with permission."
          : "Blitz uses true-random dice."
      )
    );
    const roll = el("div", { class: "row" }, "Roll once:");
    for (let d = 1; d <= a.max_dice; d++) {
      roll.append(
        el(
          "button",
          { disabled: off, "data-do": "roll", "data-dice": d, onclick: () => play({ type: "attack", source: a.source, target: a.target, blitz: false, dice: d }) },
          plural(d, "die", "dice")
        )
      );
    }
    parts.push(roll);
  }
  if (lastBattle) parts.push(battleBox(lastBattle));
  parts.push(
    el(
      "div",
      { class: "row" },
      el("button", { disabled: off, "data-do": "end_attack", onclick: () => play({ type: "end_attack" }) }, "End attacks"),
      sel.source !== null ? el("button", { disabled: off, onclick: clearSelection }, "Cancel") : null
    )
  );
  return parts;
}

function battleBox(e) {
  const box = el("div", { class: "battle" });
  if (!e.blitz) {
    box.append(
      el(
        "div",
        {},
        ...e.attacker_dice.map((d) => el("span", { class: "die att" }, String(d))),
        " v ",
        ...e.defender_dice.map((d) => el("span", { class: "die def" }, String(d)))
      )
    );
  }
  const took = e.captured ? ` You took ${tname(e.target)}!` : "";
  box.append(
    el("div", {}, `${e.blitz ? "Blitz" : "Roll"}: you lost ${e.attacker_losses}, ${view.players[e.defender].name} lost ${e.defender_losses}.${took}`)
  );
  return box;
}

// A slider for an amount from `low` to `high`, a readout, and a button that
// sends `move(n)`.
function amountRow(low, high, off, word, move) {
  const n = Math.min(Math.max(amount ?? high, low), high);
  const label = el("span", { class: "readout" }, String(n));
  const go = el("button", { class: "primary", disabled: off, "data-do": "move", onclick: () => move(Math.min(Math.max(amount ?? high, low), high)) }, `${word} ${n}`);
  const slider = el("input", {
    type: "range",
    min: low,
    max: high,
    value: n,
    disabled: off || low === high,
    "aria-label": "Armies to move",
    "data-do": "amount",
    oninput: (e) => {
      amount = Number(e.target.value);
      label.textContent = String(amount);
      go.textContent = `${word} ${amount}`;
    },
  });
  return [el("div", { class: "row" }, slider, label), go];
}

function moveInPanel(off) {
  const legal = view.legal;
  const parts = [
    el("h3", {}, "Move in"),
    el("p", {}, "You took ", strong(tname(legal.target)), ". How many armies move in from ", strong(tname(legal.source)), "?"),
  ];
  if (lastBattle) parts.push(battleBox(lastBattle));
  const [sliderRow, go] = amountRow(legal.min, legal.max, off, "Move", (n) => play({ type: "move_in", armies: n }));
  const setTo = (n) => () => {
    amount = n;
    render();
  };
  parts.push(
    sliderRow,
    el(
      "div",
      { class: "row" },
      el("button", { disabled: off, onclick: setTo(legal.min) }, `Fewest (${legal.min})`),
      el("button", { disabled: off, onclick: setTo(legal.max) }, `Most (${legal.max})`),
      go
    )
  );
  return parts;
}

function fortifyPanel(off) {
  const legal = view.legal;
  const parts = [el("h3", {}, "Fortify (optional)")];
  const move = legal.moves.find((m) => m.source === sel.source) ?? null;
  if (legal.moves.length === 0) {
    parts.push(el("p", {}, "None of your territories has armies to spare next to another of yours."));
  } else if (sel.source === null) {
    parts.push(el("p", {}, "Move armies once, along a chain of your own territories. Click where to move them from."));
  } else if (sel.target === null || move === null) {
    parts.push(
      el("p", {}, "From ", strong(tname(sel.source)), ": click a highlighted territory to move to, or click ", strong(tname(sel.source)), " again to pick another.")
    );
  } else {
    parts.push(el("p", {}, "From ", strong(tname(sel.source)), " to ", strong(tname(sel.target)), ":"));
    const [sliderRow, go] = amountRow(1, move.max, off, "Move", (n) =>
      play({ type: "fortify", source: sel.source, target: sel.target, armies: n })
    );
    parts.push(sliderRow, el("div", { class: "row" }, go));
  }
  parts.push(
    el(
      "div",
      { class: "row" },
      el("button", { disabled: off, "data-do": "skip_fortify", onclick: () => play({ type: "skip_fortify" }) }, "End turn without fortifying"),
      sel.source !== null ? el("button", { disabled: off, onclick: clearSelection }, "Cancel") : null
    )
  );
  return parts;
}

// One card: its symbol and territory. A green "+2" badge means you own the
// territory, so trading the card would put the territory bonus there.
function cardChip(card, inSet = false) {
  const wild = card.symbol === "wild";
  const bonus = card.yours && view.card_bonus > 0;
  const chip = el(
    "span",
    {
      class: `card${card.yours ? " yours" : ""}${inSet ? " in-set" : ""}`,
      title: wild ? "Wild: stands in for any symbol" : `${card.name}, ${card.symbol}${card.yours ? ". You own it." : ""}`,
    },
    el("span", { class: `sym ${card.symbol}` }, SYMBOLS[card.symbol]),
    el("span", { class: "card-name" }, card.name),
    wild ? null : el("span", { class: "card-kind" }, card.symbol),
    bonus ? el("span", { class: "card-bonus" }, `+${view.card_bonus}`) : null
  );
  chip.dataset.card = card.id;
  return chip;
}

// What a set gives, e.g. "10 armies, +2 on Brazil".
function setValue(s) {
  const bonus = s.bonus_territory === null ? "" : `, +${s.bonus_armies} on ${tname(s.bonus_territory)}`;
  return `${s.armies} armies${bonus}`;
}

function hotCards(ids) {
  for (const chip of $("hand").querySelectorAll(".card")) {
    chip.classList.toggle("hot", ids.includes(Number(chip.dataset.card)));
  }
}

// Your hand, always: every card, which three-card sets you could trade and
// what each would give now, and the key to set values. All from the view.
function renderHand() {
  const n = view.hand.length;
  $("hand-count").textContent = n === 0 ? "" : `(${n})`;
  if (n === 0) {
    $("hand").replaceChildren(el("span", { class: "muted" }, "None yet. Take a territory in a turn to draw one."));
  } else {
    const inSet = new Set(view.hand_sets.flatMap((s) => s.cards));
    $("hand").replaceChildren(...view.hand.map((c) => cardChip(c, inSet.has(c.id))));
  }

  const byId = new Map(view.hand.map((c) => [c.id, c]));
  const parts = [];
  if (view.hand_sets.length > 0) {
    parts.push(el("p", { class: "sets-title" }, `${plural(view.hand_sets.length, "set", "sets")} you could trade now:`));
    const list = el("ul", { class: "hand-sets" });
    for (const s of view.hand_sets) {
      list.append(
        el(
          "li",
          { "data-set": s.cards.join(",") },
          el("span", { class: "set-cards" }, s.cards.map((id) => byId.get(id).name).join(" + ")),
          el("span", { class: "value" }, setValue(s))
        )
      );
    }
    parts.push(list);
  } else if (n > 0) {
    parts.push(el("p", { class: "muted" }, "No set yet."));
  }
  const key = view.set_values.map((v) => `${v.name} ${v.armies}`).join(" · ");
  parts.push(
    el(
      "p",
      { class: "muted key" },
      "A set is three of one symbol, one of each, or any two plus a wild (★)." +
        (key ? ` Values: ${key}.` : "") +
        (view.card_bonus > 0 ? ` +${view.card_bonus}: you own that territory, so trading the card puts ${view.card_bonus} armies there.` : "") +
        ` With ${view.must_trade_at} or more cards you must trade: at the start of your turn, or straight after` +
        " knocking a player out and taking their cards."
    )
  );
  $("hand-sets").replaceChildren(...parts);
}

// ---- The +2 hint: which territory a card set's bonus would go on --------------------------

// Whichever set is under the mouse, in your hand or the trade panel.
document.addEventListener("mouseover", (e) => {
  const node = e.target instanceof Element ? e.target.closest("[data-set]") : null;
  setHint(node ? node.dataset.set : null);
});
document.addEventListener("mouseout", (e) => {
  if (e.relatedTarget === null) setHint(null); // the mouse left the page
});

function setHint(key) {
  if (key === hintKey) return;
  hintKey = key;
  applyHint();
}

// The set under the mouse: its cards light up in your hand, and the
// territory that would get the +2 bonus (from the engine's trade_value, in
// the view's hand_sets) lights up on the map with a "+2" badge, and the note
// under your cards says so in words. render() calls it too, so the hint stays
// put while the page redraws.
function applyHint() {
  if (view === null) return;
  const s = hintKey === null ? null : (view.hand_sets.find((x) => x.cards.join(",") === hintKey) ?? null);
  const t = s === null ? null : s.bonus_territory;
  hotCards(s === null ? [] : s.cards);
  markers.forEach((marker, i) => {
    marker.classList.toggle("bonus-hint", i === t);
    if (i === t) marker.dataset.bonus = `+${s.bonus_armies}`;
  });

  const note = $("bonus-note");
  note.hidden = view.card_bonus === 0 || view.hand_sets.length === 0;
  if (s === null) {
    note.replaceChildren(`Point at a set to see where its +${view.card_bonus} would go.`);
  } else if (t === null) {
    note.replaceChildren(`No +${view.card_bonus} with this set: you own none of its territories.`);
  } else {
    const where = markers.length > 0 ? " (lit up on the map)" : "";
    note.replaceChildren(strong(`+${s.bonus_armies}`), " would go straight onto ", strong(tname(t)), `, which you own${where}.`);
  }
}

// Every player, strongest first: most troops on the board, then most
// territories; knocked-out players last. The strongest player still in is
// marked as the leader. "Next" is the armies they'd get at the start of their
// next turn if the board stayed as it is, before any cards (the engine's
// reinforcements()). All the numbers come from the view.
function renderPlayers() {
  const now = performance.now();
  const ranked = [...view.players].sort(
    (a, b) => a.out - b.out || b.armies - a.armies || b.territories - a.territories || a.seat - b.seat
  );
  const leader = ranked[0].out ? null : ranked[0].seat;
  const head = el(
    "div",
    { class: "player head" },
    el("span"),
    el("span", {}, ""),
    el("span", { class: "num", title: "Territories owned" }, "Land"),
    el("span", { class: "num", title: "Troops on the board" }, "Troops"),
    el("span", { class: "num", title: "Armies at the start of their next turn, if the board stayed as it is (before cards)" }, "Next"),
    el("span", { class: "num", title: "Cards held" }, "Cards")
  );
  const rows = ranked.map((p) => {
    const seat = p.seat;
    const current = seat === view.current_player && !view.over;
    const name = el("span", { class: "name" }, playerTag(seat));
    if (seat === leader) name.append(el("span", { class: "leader-badge", title: "Most troops on the board" }, "Leader"));
    const row = el(
      "div",
      { class: `player${p.out ? " out" : ""}${current ? " current" : ""}`, style: `--c:${colourOf(seat)}` },
      el("span", { class: "turn-mark" }, current ? "▶" : ""),
      name,
      ...(p.out
        ? [el("span", { class: "gone" }, "Knocked out")]
        : [
            el("span", { class: "num" }, String(p.territories)),
            el("span", { class: "num" }, fmt(p.armies)),
            el("span", { class: "num" }, `+${p.next_turn_armies}`),
            el("span", { class: "num" }, String(p.cards)),
          ])
    );
    // A player just knocked out fades out. Rows are redrawn on every move, so
    // the fade picks up where it was (a negative delay) instead of restarting.
    const since = outSince.get(seat);
    if (p.out && since !== undefined && now - since < FADE_MS) {
      row.classList.add("fading");
      row.style.animationDelay = `${-(now - since)}ms`;
    }
    return row;
  });
  $("players").replaceChildren(head, ...rows);
  $("turn-order").replaceChildren(
    "Turn order: ",
    ...view.turn_order.flatMap((seat, i) => [
      i > 0 ? " → " : "",
      el(
        "span",
        { class: view.players[seat].out ? "struck" : seat === view.current_player && !view.over ? "now" : "" },
        view.players[seat].short // the player panel above has each bot's personality
      ),
    ])
  );
  // Every continent with its bonus and who holds it whole, and since when.
  $("continents").replaceChildren(
    el("div", { class: "continent-row head" }, el("span", {}, "Continent"), el("span", { class: "num" }, "Bonus"), el("span", {}, "Held by")),
    ...view.continents.map((c) =>
      el(
        "div",
        { class: `continent-row${c.owner === null ? "" : " held"}`, "data-continent": c.id, style: c.owner === null ? null : `--c:${colourOf(c.owner)}` },
        el("span", {}, c.name),
        el("span", { class: "num" }, `+${c.bonus}`),
        c.owner === null
          ? el("span", { class: "muted" }, "nobody")
          : el(
              "span",
              { title: c.since === null ? null : `Held whole since round ${c.since}` },
              swatch(c.owner),
              view.players[c.owner].name,
              c.since === null ? null : el("span", { class: "muted" }, ` · since round ${c.since}`)
            )
      )
    )
  );
}

function addEvents(events) {
  const list = $("log");
  for (const e of events) {
    const li = el("li", { class: e.kind }, swatch(e.seat), e.text);
    if (e.seat === humanSeat) li.classList.add("by-you");
    else if ((e.kind === "capture" || e.kind === "knockout") && e.defender === humanSeat) li.classList.add("against-you");
    list.prepend(li); // newest at the top
  }
  while (list.childElementCount > LOG_ROWS) list.lastElementChild.remove();
}

// ---- Playing ----------------------------------------------------------------------------

// Take in a reply from act() or bot_step(): the new view and what happened.
function applyReply(reply) {
  const before = view;
  view = reply.view;
  winCache.clear();
  recent = new Set(reply.events.flatMap((e) => e.territories));
  captured = new Set(reply.events.filter((e) => e.kind === "capture").map((e) => e.territories[0]));
  const yourAttack = reply.events.find((e) => e.kind === "attack" && e.seat === humanSeat);
  if (yourAttack) lastBattle = yourAttack;
  if (!view.your_turn || !["attack", "move_in"].includes(view.phase)) lastBattle = null;
  addEvents(reply.events);
  animateEvents(reply.events);

  if (before === null || before.phase !== view.phase || before.current_player !== view.current_player) {
    // A new part of the turn: start choosing afresh, except that after a
    // move-in you carry on from the territory you just took, if you can.
    const tookFrom = before?.phase === "move_in" && before.legal ? before.legal.target : null;
    sel = { source: null, target: null };
    commit = null;
    amount = null;
    if (tookFrom !== null && view.your_turn && view.phase === "attack" && view.legal.attacks.some((a) => a.source === tookFrom)) {
      sel.source = tookFrom;
    }
  }
  keepValidSelection();
  render();
}

// ---- Animations ---------------------------------------------------------------------------
//
// For people watching only: losses float up from both territories of an
// attack, a captured territory flashes in its new owner's colour, and a
// knockout gets a banner while the player's row fades out. They're drawn from
// the events the engine reports and never change the game. The Animations
// box turns them off (?animations=0 too, which scripts/check_browser.py uses).

// Animations start on unless ?animations=0, your last choice on this
// computer, or your system's "reduce motion" setting says otherwise.
function initialAnimations() {
  const asked = params.get("animations");
  if (asked === "0" || asked === "1") return asked === "1";
  try {
    const saved = localStorage.getItem("animations");
    if (saved === "on" || saved === "off") return saved === "on";
  } catch {
    // Storage can be blocked (private windows): use the default.
  }
  return !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function applyAnimationSetting() {
  document.body.classList.toggle("no-anim", !animationsOn());
  if (!animationsOn()) {
    $("effects").replaceChildren();
    $("banners").replaceChildren();
    outSince.clear();
  }
}

function animateEvents(events) {
  if (!animationsOn()) return;
  // With no delay between moves, effects on the map would only flicker, so
  // they're kept for your own moves.
  const quick = fastForward || checkMode || botDelay() === 0;
  for (const e of events) {
    if (e.kind === "knockout") {
      outSince.set(e.defender, performance.now());
      showBanner(e);
    }
    if (markers.length === 0 || (quick && (e.seat !== humanSeat || autoplayOn()))) continue;
    if (e.kind === "attack") {
      if (e.attacker_losses > 0) spawnEffect(e.source, "loss", `−${e.attacker_losses}`);
      if (e.defender_losses > 0) spawnEffect(e.target, "loss", `−${e.defender_losses}`);
    } else if (e.kind === "capture") {
      spawnEffect(e.territories[0], "flash", null, colourOf(e.seat));
    }
  }
}

// One short effect on territory t, removed when its animation ends.
function spawnEffect(t, kind, text, colour = null) {
  const marker = markers[t];
  const node = el("div", { class: `effect ${kind}`, style: `left:${marker.style.left};top:${marker.style.top}` }, text);
  node.style.setProperty("--s", marker.style.getPropertyValue("--s") || "1");
  if (colour !== null) node.style.setProperty("--c", colour);
  node.addEventListener("animationend", () => node.remove());
  setTimeout(() => node.remove(), 3000); // in case the animation never runs (a hidden tab)
  const layer = $("effects");
  layer.append(node);
  while (layer.childElementCount > EFFECT_LIMIT) layer.firstElementChild.remove();
}

// "Bot 3 is out! You take their 4 cards", over the top of the map.
function showBanner(e) {
  const out = view.players[e.defender].name;
  const by = view.players[e.seat].name;
  const cards = e.cards > 0 ? plural(e.cards, "card", "cards") : null;
  let text;
  if (e.defender === humanSeat) text = `You're out! ${cards ? `${by} takes your ${cards}` : `${by} knocked you out`}`;
  else if (e.seat === humanSeat) text = `${out} is out!${cards ? ` You take their ${cards}` : ""}`;
  else text = `${out} is out!${cards ? ` ${by} takes their ${cards}` : ""}`;
  const banner = el("div", { class: "banner", style: `--c:${colourOf(e.defender)}` }, swatch(e.defender), text);
  banner.addEventListener("animationend", () => banner.remove());
  setTimeout(() => banner.remove(), 4000);
  $("banners").replaceChildren(banner); // a newer knockout replaces the last banner
}

function keepValidSelection() {
  const legal = view.your_turn ? view.legal : null;
  if (legal !== null && view.phase === "move_in") {
    sel = { source: legal.source, target: legal.target }; // shown on the map; nothing to click
    return;
  }
  const sourceOk = (s) =>
    legal !== null &&
    ((view.phase === "reinforce" && legal.territories.includes(s)) ||
      (view.phase === "attack" && legal.attacks.some((a) => a.source === s)) ||
      (view.phase === "fortify" && legal.moves.some((m) => m.source === s)));
  const pairOk = (s, t) =>
    legal !== null &&
    ((view.phase === "attack" && legal.attacks.some((a) => a.source === s && a.target === t)) ||
      (view.phase === "fortify" && legal.moves.some((m) => m.source === s && m.targets.includes(t))));
  if (sel.source !== null && !sourceOk(sel.source)) sel = { source: null, target: null };
  if (sel.target !== null && !pairOk(sel.source, sel.target)) sel.target = null;
}

// Send one of your moves to the engine. Returns the reply.
function sendMove(action) {
  const reply = JSON.parse(game.act(JSON.stringify(action)));
  if (reply.ok) applyReply(reply);
  else setStatus(`That move was refused: ${reply.error}`, "error");
  return reply;
}

// A move from a button: send it, then let the bots play if it's their turn.
function play(action) {
  if (!canAct()) return;
  try {
    const reply = sendMove(action);
    if (reply.ok && !view.your_turn) runBots();
  } catch (err) {
    fail(err);
  }
}

// Before the autoplay bot's move is sent, show what it picked on the map.
function showAutoplayChoice(action) {
  if ("source" in action) sel = { source: action.source, target: action.target };
  else if ("territory" in action) sel = { source: action.territory, target: null };
  if (action.type === "attack" && action.blitz) commit = action.commit;
  render();
}

// Let the bots move, one move at a time with the chosen delay, until it's
// your turn (or, with autoplay, until the game ends). Returns a promise that
// resolves when they stop; botLoop always holds the latest one.
let botLoop = Promise.resolve();
function runBots() {
  botLoop = botsMove();
  return botLoop;
}

async function botsMove() {
  const token = ++loopToken;
  let lastYield = performance.now();
  try {
    while (token === loopToken && !view.over) {
      if (view.your_turn && !autoplayOn()) break;
      const wait = fastForward || checkMode ? 0 : botDelay();
      if (wait > 0) {
        await pause(wait);
      } else if (performance.now() - lastYield > 25) {
        await pause(0); // let the page redraw now and then
        lastYield = performance.now();
      }
      if (token !== loopToken) return;
      let reply;
      if (view.your_turn) {
        if (!autoplayOn()) break;
        const pick = JSON.parse(game.autoplay_action());
        if (!pick.ok) throw new Error(pick.error);
        showAutoplayChoice(pick.action);
        reply = sendMove(pick.action);
      } else {
        reply = JSON.parse(game.bot_step());
        if (reply.ok) applyReply(reply);
      }
      if (!reply.ok) throw new Error(reply.error);
    }
    if (token === loopToken && view.over) showEnd();
  } catch (err) {
    fail(err);
  }
}

function finishNow() {
  fastForward = true;
  render();
}

function newGame(seed) {
  loopToken++; // stop any bots still moving in the old game
  if (game !== null) game.destroy(); // free the Python object
  game = null;
  view = null;
  fastForward = false;
  lastBattle = null;
  recent = new Set();
  captured = new Set();
  outSince = new Map();
  $("effects").replaceChildren();
  $("banners").replaceChildren();
  $("log").replaceChildren();
  $("end").hidden = true;
  // In check mode a RandomBot plays your seat, whatever the other bots, as
  // its moves can always be clicked; otherwise a bot of the same kind does
  // when you hand it your seat. (Leave the argument out rather than pass
  // null: Pyodide turns a JavaScript null into jsnull, not None.)
  const kind = botsFromBox();
  game = checkMode
    ? python.bridge.HumanGame(seed, humanSeat, kind, "random")
    : python.bridge.HumanGame(seed, humanSeat, kind);
  const opening = JSON.parse(game.start());
  setUpOutlines(opening.view.continents);
  applyReply(opening);
  $("bot-about").textContent = view.bots.about;
  document.title = `Strategy game: deal ${seed} v ${view.bots.plural}`;
  return runBots();
}

// ---- The end ------------------------------------------------------------------------------

function showEnd() {
  const r = view.result;
  const w = r.winner;
  $("headline").replaceChildren(
    ...(w === null ? ["A draw: the round limit was reached"] : w === humanSeat ? ["You win!"] : [playerTag(w), " wins"])
  );
  $("length").textContent = `${r.rounds} rounds, ${fmt(r.turns)} turns and ${fmt(r.moves)} moves.`;
  $("order").replaceChildren(...r.finishing_order.map((seat) => el("li", {}, playerTag(seat))));
  $("replay-cmd").textContent = `python scripts/replay_log.py ~/Downloads/game-${view.seed}.json`;
  $("end").hidden = false;
  render();
}

$("download").addEventListener("click", () => {
  if (game === null || !view?.over) return;
  const log = JSON.parse(game.log());
  log.made_with = {
    page: "index.html",
    commit: python.manifest.commit ?? null,
    built: python.manifest.built ?? null,
    ...python.versions,
    saved_at: new Date().toISOString(),
  };
  downloadJson(`game-${view.seed}.json`, log);
});

// ---- Speed test and check mode ---------------------------------------------------------

async function speedTest() {
  let moves = 0;
  let seconds = 0;
  const results = [];
  for (let i = 0; i < SPEED_GAMES; i++) {
    $("speed-result").textContent = `Speed test: game ${i + 1} of ${SPEED_GAMES}…`;
    await pause(0); // let the page redraw between games
    const r = JSON.parse(python.bridge.speed_test(SPEED_FIRST_SEED + i, 1));
    moves += r.moves;
    seconds += r.seconds;
    results.push(...r.results);
  }
  const result = { games: SPEED_GAMES, moves, seconds, moves_per_second: Math.round(moves / seconds), results };
  const cmd = el("code", {}, "python scripts/seed_result.py");
  $("speed-result").replaceChildren(
    el("p", { class: "big" }, `${fmt(result.moves_per_second)} moves per second`),
    el(
      "p",
      { class: "muted" },
      `${SPEED_GAMES} random-bot games (seeds ${SPEED_FIRST_SEED} to ${SPEED_FIRST_SEED + SPEED_GAMES - 1}): ` +
        `${fmt(moves)} moves in ${seconds.toFixed(2)} s of Python time. The same games on a computer: `,
      cmd
    )
  );
  return result;
}

// ---- Check mode (?check=1), for scripts/check_browser.py ------------------------------------
//
// A RandomBot chooses each of your moves (whichever bots fill the other
// seats, ?bots=...), and the page makes it the way you would: by clicking
// the highlighted markers and the buttons, and setting the sliders. The
// buttons send the JSON moves to the engine. Any move the page can't click,
// or that doesn't come out as exactly that one move, stops the check.
// Afterwards the page replays its own log, runs the speed test and logs
// everything to the console.

function clickMarker(t) {
  const marker = markers[t];
  if (!marker) throw new Error(`there's no marker for ${tname(t)}: is map.json complete?`);
  if (!["pickable", "target", "selected", "chosen"].some((c) => marker.classList.contains(c))) {
    throw new Error(`${tname(t)} isn't highlighted, so it can't be clicked (${view.phase})`);
  }
  marker.click();
}

function actionControl(selector) {
  const control = $("action").querySelector(selector);
  if (control === null || control.disabled) throw new Error(`the page has no ${selector} to use (${view.phase})`);
  return control;
}

function setSlider(selector, value) {
  const slider = $("action").querySelector(selector);
  if (slider === null) throw new Error(`the page has no ${selector} slider (${view.phase})`);
  if (Number(slider.value) === value) return;
  if (slider.disabled || value < Number(slider.min) || value > Number(slider.max)) {
    throw new Error(`the ${selector} slider can't be set to ${value} (${slider.min} to ${slider.max})`);
  }
  slider.value = value;
  slider.dispatchEvent(new Event("input"));
}

function clickThrough(a) {
  const before = view.moves;
  const turnBefore = view.turn;
  switch (a.type) {
    case "trade":
      actionControl(`[data-do="trade"][data-cards="${a.cards.join(",")}"]`).click();
      break;
    case "skip_trade":
    case "end_attack":
    case "skip_fortify":
      actionControl(`[data-do="${a.type}"]`).click();
      break;
    case "place":
      clickMarker(a.territory);
      actionControl(`[data-do="place"][data-armies="${a.armies}"]`).click();
      break;
    case "attack":
      if (sel.source !== a.source) clickMarker(a.source);
      if (sel.target !== a.target) clickMarker(a.target);
      if (a.blitz) {
        setSlider('[data-do="commit"]', a.commit ?? Number(actionControl('[data-do="commit"]').max));
        actionControl('[data-do="blitz"]').click();
      } else {
        actionControl(`[data-do="roll"][data-dice="${a.dice}"]`).click();
      }
      break;
    case "move_in":
      setSlider('[data-do="amount"]', a.armies);
      actionControl('[data-do="move"]').click();
      break;
    case "fortify":
      clickMarker(a.source);
      clickMarker(a.target);
      setSlider('[data-do="amount"]', a.armies);
      actionControl('[data-do="move"]').click();
      break;
    default:
      throw new Error(`unknown move ${JSON.stringify(a)}`);
  }
  // The click must have made exactly this move. (If it ended your turn, the
  // bots may already have moved too.)
  const made = JSON.parse(game.move_at(before));
  if (made === null || made.seat !== humanSeat || JSON.stringify(made.action) !== JSON.stringify(a)) {
    throw new Error(`clicking for ${JSON.stringify(a)} made ${JSON.stringify(made)} instead`);
  }
  if (view.turn === turnBefore && view.moves !== before + 1) throw new Error(`clicking for ${JSON.stringify(a)} made more than one move`);
}

async function checkRun(seed) {
  $("autoplay").checked = false;
  const start = performance.now();
  await newGame(seed);
  let clicks = 0;
  while (!view.over) {
    if (document.body.dataset.state === "error") throw new Error("the page stopped with an error");
    if (!view.your_turn) {
      await runBots(); // you're out: the bots finish the game
      continue;
    }
    const pick = JSON.parse(game.autoplay_action());
    if (!pick.ok) throw new Error(pick.error);
    clickThrough(pick.action);
    clicks++;
    await botLoop; // the bots' turns, if the move ended yours
    if (clicks % 20 === 0) await pause(0);
  }
  const gameSeconds = (performance.now() - start) / 1000;
  const summary = JSON.parse(game.log_summary());
  const own = JSON.parse(game.check_own_log());
  const speed = await speedTest();
  const out = {
    bots: view.bots.kind,
    result: view.result,
    log: { ...summary, replay_same_state: own.same_state, replay_same_result: own.same_result },
    animations: animationsOn(),
    outlines: outlineModes,
    game_seconds: gameSeconds,
    speed,
    versions: python.versions,
  };
  $("result-json").textContent = JSON.stringify(out);
  console.log(`RESULT_JSON ${JSON.stringify(out)}`); // read by scripts/check_browser.py
}

// ---- Buttons and starting up --------------------------------------------------------------

function seedFromBox() {
  const seed = wholeNumber($("seed").value, null);
  if (seed === null) throw new Error("the deal number must be a whole number, 0 or more");
  const url = new URL(location.href);
  url.searchParams.set("seed", seed);
  history.replaceState(null, "", url);
  return seed;
}

// Which bots to play against, from the Bots menu; kept in the address too.
function botsFromBox() {
  const kind = $("bots").value;
  const url = new URL(location.href);
  if (kind === "random") url.searchParams.delete("bots");
  else url.searchParams.set("bots", kind);
  history.replaceState(null, "", url);
  return kind;
}

$("new-game").addEventListener("click", () => {
  try {
    newGame(seedFromBox());
  } catch (err) {
    fail(err);
  }
});

$("bot-delay").addEventListener("input", () => {
  const ms = botDelay();
  $("bot-delay-label").textContent = ms === 0 ? "no delay" : `${ms} ms a move`;
});

$("autoplay").addEventListener("change", () => {
  if (view === null) return;
  render();
  if (autoplayOn() && view.your_turn && !view.over) runBots();
});

$("animations").addEventListener("change", () => {
  try {
    localStorage.setItem("animations", animationsOn() ? "on" : "off");
  } catch {
    // Storage can be blocked: the choice lasts until the page is closed.
  }
  applyAnimationSetting();
  if (view !== null) render();
});

$("speed-test").addEventListener("click", async () => {
  $("speed-test").disabled = true;
  try {
    const result = await speedTest();
    $("result-json").textContent = JSON.stringify({ speed: result, versions: python.versions });
  } catch (err) {
    fail(err);
  } finally {
    $("speed-test").disabled = false;
  }
});

// Any error the page doesn't catch is shown, and stops scripts/check_browser.py.
window.addEventListener("error", (e) => fail(e.error ?? new Error(e.message)));
window.addEventListener("unhandledrejection", (e) => fail(e.reason instanceof Error ? e.reason : new Error(String(e.reason))));

humanSeat = wholeNumber(params.get("seat"), 0);
$("seed").value = wholeNumber(params.get("seed"), 0);
$("animations").checked = initialAnimations();
applyAnimationSetting();
if ([...$("bots").options].some((o) => o.value === params.get("bots"))) $("bots").value = params.get("bots");

(async () => {
  try {
    python = await startPython(setStatus);
    territories = JSON.parse(python.bridge.territories());
    const m = python.manifest;
    const built = m.built ? ` on ${m.built.replace("T", " ").replace("+00:00", " UTC")}` : "";
    $("versions").textContent =
      `Pyodide ${python.versions.pyodide}, Python ${python.versions.python}, numpy ${python.versions.numpy}. ` +
      `${m.files.length} engine and bot files from commit ${m.commit ?? "unknown"}, built${built}.`;
    await setUpMap();
    $("new-game").disabled = $("speed-test").disabled = false;
    if (checkMode) {
      await checkRun(seedFromBox());
      document.body.dataset.state = "done";
      return;
    }
    const started = newGame(seedFromBox());
    document.body.dataset.state = "ready";
    // Once the bots have played up to your first turn, say so in the console:
    // scripts/check_browser.py opens the page normally too, for each kind of
    // bot, and checks the game starts with no errors.
    started.then(() => {
      if (document.body.dataset.state === "error" || view === null) return;
      const ready = { bots: view.bots.kind, seed: view.seed, your_turn: view.your_turn, over: view.over, moves: view.moves, outlines: outlineModes };
      console.log(`PAGE_READY ${JSON.stringify({ ...ready, log: JSON.parse(game.log_summary()) })}`);
    });
  } catch (err) {
    fail(err);
  }
})();
