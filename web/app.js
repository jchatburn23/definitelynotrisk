// Page logic for index.html (milestone M3): you against five AI bots
// (RandomBots, or GreedyBots from the Bots menu or ?bots=greedy).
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
  console.error(`PAGE_ERROR ${err.message}`); // read by scripts/check_browser.py
  const lines = String(err.message).trim().split("\n");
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
  return el("span", {}, swatch(seat), p.name, p.ai ? el("span", { class: "ai-badge", title: `An AI bot (${view.bots.name})` }, "AI") : null);
}

function showNotice(...content) {
  $("notice").replaceChildren(...content);
  $("notice").hidden = false;
}

const autoplayOn = () => $("autoplay").checked;
const canAct = () => view !== null && view.your_turn && !autoplayOn();
const botDelay = () => Number($("bot-delay").value);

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

function renderMarkers() {
  if (markers.length === 0) return;
  const { pickable, targets } = clickable();
  markers.forEach((marker, t) => {
    const owner = view.owners[t];
    marker.style.background = colourOf(owner);
    marker.style.color = TEXT_COLOURS[colourIndex(owner)];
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
    `${owner.ai ? `${owner.name} (AI)` : "You"} · ${plural(armies, "army", "armies")}`
  );
  tip.style.left = markers[t].style.left;
  tip.style.top = markers[t].style.top;
  tip.hidden = false;
}

// ---- The panels -------------------------------------------------------------------------

function render() {
  if (view === null) return;
  renderMarkers();
  renderStatus();
  renderAction();
  renderHand();
  renderPlayers();
}

function renderStatus() {
  if (view.over) {
    const w = view.result.winner;
    setStatus(w === null ? "Game over: a draw" : w === humanSeat ? "Game over: you win!" : `Game over: ${view.players[w].name} (AI) wins`);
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
  const who = `${view.players[view.current_player].name} (AI)`;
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
    parts.unshift(el("p", { class: "muted" }, `A ${view.bots.name} is playing your seat. Untick “Let a bot play my seat” to take over.`));
  }
  box.replaceChildren(...parts);
}

function tradePanel(off) {
  const legal = view.legal;
  const parts = [
    el("h3", {}, "Trade cards"),
    el(
      "p",
      {},
      legal.can_skip
        ? "You can trade a set for more armies now, or keep your cards."
        : `You hold ${view.hand.length} cards, so you must trade.`
    ),
  ];
  const byId = new Map(view.hand.map((c) => [c.id, c]));
  for (const s of legal.sets) {
    parts.push(
      el(
        "div",
        { class: "set", onmouseenter: () => hotCards(s.cards), onmouseleave: () => hotCards([]) },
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
          { onmouseenter: () => hotCards(s.cards), onmouseleave: () => hotCards([]) },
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
        ` With ${view.must_trade_at} cards you must trade.`
    )
  );
  $("hand-sets").replaceChildren(...parts);
}

function renderPlayers() {
  const rows = view.turn_order.map((seat) => {
    const p = view.players[seat];
    const now = seat === view.current_player && !view.over;
    return el(
      "div",
      { class: `player${p.out ? " out" : ""}${now ? " current" : ""}` },
      el("span", { class: "turn-mark" }, now ? "▶" : ""),
      el("span", { class: "name" }, playerTag(seat)),
      el(
        "span",
        { class: "stats" },
        p.out ? "Knocked out" : `${p.territories} territories · ${fmt(p.armies)} armies · ${plural(p.cards, "card", "cards")}`
      )
    );
  });
  $("players").replaceChildren(...rows);
  $("continents").replaceChildren(
    ...view.continents.map((c) =>
      el(
        "div",
        {},
        el("span", {}, `${c.name} (+${c.bonus})`),
        c.owner === null ? el("span", {}, "–") : el("span", {}, swatch(c.owner), view.players[c.owner].name)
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
  $("log").replaceChildren();
  $("end").hidden = true;
  game = python.bridge.HumanGame(seed, humanSeat, botsFromBox());
  applyReply(JSON.parse(game.start()));
  $("bot-about").textContent = view.bots.about;
  document.title = `Strategy game: deal ${seed} v ${view.bots.name}s`;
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
// A RandomBot chooses each of your moves, and the page makes it the way you
// would: by clicking the highlighted markers and the buttons, and setting
// the sliders. The buttons send the JSON moves to the engine. Any move the
// page can't click, or that doesn't come out as exactly that one move, stops
// the check. Afterwards the page replays its own log, runs the speed test
// and logs everything to the console.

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
    result: view.result,
    log: { ...summary, replay_same_state: own.same_state, replay_same_result: own.same_result },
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
    newGame(seedFromBox());
    document.body.dataset.state = "ready";
  } catch (err) {
    fail(err);
  }
})();
