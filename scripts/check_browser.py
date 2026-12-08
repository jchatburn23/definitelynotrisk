"""Check the game page plays the same game as Python, in headless Chrome.

1. Rebuilds web/py/ (scripts/build_web.py).
2. Serves web/ on a free local port with scripts/serve_local.py and opens
   the page in Google Chrome with no window, in check mode (?check=1), with
   the animations off (?animations=0), as nothing is watching, against the
   bots --bots names (?bots=..., RandomBots by default). There a RandomBot
   chooses each of your moves through the whole game of deal SEED, whatever
   the other bots, and the page makes it the way you would: clicking the
   highlighted markers and the buttons and setting the sliders, which send
   the JSON moves to bridge.HumanGame. A move it can't click, or that comes
   out as anything but that move, stops the check. The page then replays its
   own game log, times the 20-game speed batch (always RandomBots), and logs
   its result to the browser console.
3. Plays the same game in Python here (bridge.autoplay_game) and checks
   that the browser's game has the same result as scripts/seed_result.py
   (with the same --bots), the very same game log (same moves and the same
   SHA-256 fingerprint), and that the log replays to the same final state on
   both sides. Checks every game of the speed batch too.
4. Opens the page again for normal play (no check mode), once for each
   kind of bot, as someone visiting it would. The bots move with their
   usual delay until it's your first turn; the page must get there with no
   error, against the right bots, with the same moves (and the same game
   log so far) as HumanGame in Python. Check mode passes the bot for your
   seat in a way normal play doesn't, so this catches what it can't.
5. Checks the continent outlines: which continents get an outline and
   which get rings instead (where an outline would cover another
   continent's marker), worked out here from web/map.json with app.js's
   sizes, must be what the page worked out (``expected_outlines``).
6. Prints moves per second in the browser and on this machine, and saves
   everything to runs/browser_check.json (runs/browser_check-greedy.json,
   runs/browser_check-heuristic.json and runs/browser_check-mixed.json for
   the other bots).

Needs Google Chrome and an internet connection (Pyodide comes from the
jsDelivr CDN). Run it from the project folder:

    python scripts/check_browser.py                    # deal 0, RandomBots
    python scripts/check_browser.py --seed 7
    python scripts/check_browser.py --bots greedy      # or heuristic, or mixed
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WEB))
sys.path.insert(0, str(ROOT / "scripts"))

from bridge import TABLE_KINDS, HumanGame, autoplay_game, check_log, log_digest, speed_test, versions  # noqa: E402
from build_web import build  # noqa: E402
from seed_result import SPEED_FIRST_SEED, SPEED_GAMES, seed_result  # noqa: E402
from serve_local import make_server  # noqa: E402

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PRIVATE_MAP = ROOT / "assets" / "private" / "map.png"


def _app_constant(name: str) -> float:
    """A number from web/app.js, e.g. ``const OUTLINE_RADIUS = 2.0;``."""
    found = re.search(rf"^const {name} = ([0-9.]+);", (WEB / "app.js").read_text(), re.M)
    if found is None:
        raise RuntimeError(f"web/app.js has no 'const {name} = <number>;'")
    return float(found.group(1))


def _map_size() -> tuple[int, int]:
    """The map image's size in pixels, as the page sees it: the private
    screenshot's (from its PNG header), or the plain board's."""
    if PRIVATE_MAP.exists():
        head = PRIVATE_MAP.read_bytes()[:24]
        return struct.unpack(">II", head[16:24])
    found = re.search(r"^const PLAIN_MAP_SIZE = \[(\d+), (\d+)\];", (WEB / "app.js").read_text(), re.M)
    return int(found.group(1)), int(found.group(2))


def expected_outlines() -> dict:
    """Which continents the page should outline ("outline") and which get
    rings instead ("rings"), worked out from web/map.json the way app.js
    does: an outline reaches (OUTLINE_RADIUS + OUTLINE_WIDTH) marker radii
    from the continent's markers and the lines joining its neighbouring
    territories, and must keep clear of every other marker at its biggest
    (BIGGEST_MARKER). Empty if map.json isn't complete."""
    from engine.map_classic import CONTINENT_IDS, CONTINENT_TERRITORIES, NEIGHBOURS, TERRITORY_IDS

    positions = json.loads((WEB / "map.json").read_text())
    if any(t not in positions for t in TERRITORY_IDS):
        return {}
    width, height = _map_size()
    points = [(positions[t]["x"] * width, positions[t]["y"] * height) for t in TERRITORY_IDS]
    radius = _app_constant("MARKER_RADIUS") * width
    reach = (_app_constant("OUTLINE_RADIUS") + _app_constant("OUTLINE_WIDTH") + _app_constant("BIGGEST_MARKER")) * radius

    def segment_distance(p, a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length2 = dx * dx + dy * dy
        k = 0 if length2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2))
        return math.hypot(p[0] - a[0] - k * dx, p[1] - a[1] - k * dy)

    modes = {}
    for c, members in enumerate(CONTINENT_TERRITORIES):
        inside = set(members)
        lines = [(points[t], points[n]) for t in members for n in NEIGHBOURS[t] if n in inside and n > t]
        clear = all(
            min([math.dist(points[t], points[m]) for m in members] + [segment_distance(points[t], a, b) for a, b in lines]) >= reach
            for t in range(len(points))
            if t not in inside
        )
        modes[CONTINENT_IDS[c]] = "outline" if clear else "rings"
    return modes
RESULT_TAG = "RESULT_JSON "
READY_TAG = "PAGE_READY "
ERROR_TAG = "PAGE_ERROR "


def parse_console_line(line: str):
    """Pick the page's result, ready signal or error out of one line of
    Chrome's log.

    Chrome logs ``console.log("RESULT_JSON {...}")`` as
    ``[...:INFO:CONSOLE:252] "RESULT_JSON {...}", source: http://... (252)``.
    Returns ``("result", dict)``, ``("ready", dict)``, ``("error", message)``
    or None. Check mode logs a result at the end; normal play logs that it's
    ready once the bots have played up to your first turn.
    """
    for tag, kind in ((RESULT_TAG, "result"), (READY_TAG, "ready"), (ERROR_TAG, "error")):
        if tag in line:
            text = line.split(tag, 1)[1]
            end = text.rfind('", source:')
            text = text[:end] if end != -1 else text.rstrip()
            return (kind, text) if kind == "error" else (kind, json.loads(text))
    return None


def run_page(url: str, chrome: str, timeout: float, want: str = "result") -> dict:
    """Open ``url`` in headless Chrome and wait for the page's result (or,
    with ``want="ready"``, for it to say it's ready)."""
    lines: queue.Queue[str] = queue.Queue()
    with tempfile.TemporaryDirectory() as profile:
        command = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            f"--user-data-dir={profile}",
            "--enable-logging=stderr",
            "--v=0",
            url,
        ]
        chrome_process = subprocess.Popen(
            command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace"
        )
        reader = threading.Thread(target=lambda: [lines.put(line) for line in chrome_process.stderr], daemon=True)
        reader.start()
        deadline = time.monotonic() + timeout
        try:
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"the page didn't finish within {timeout:.0f} s")
                try:
                    line = lines.get(timeout=min(left, 1.0))
                except queue.Empty:
                    if chrome_process.poll() is not None:
                        raise RuntimeError("Chrome closed before the page finished") from None
                    continue
                found = parse_console_line(line)
                if found and found[0] == want:
                    return found[1]
                if found and found[0] == "error":
                    raise RuntimeError(f"the page reported an error: {found[1]}")
        finally:
            chrome_process.terminate()
            try:
                chrome_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                chrome_process.kill()


def python_opening(seed: int, bots: str) -> dict:
    """What the page must show after opening normally against ``bots``:
    HumanGame in Python with the bots moving up to your first turn."""
    game = HumanGame(seed, 0, bots)
    while not game.over() and not game.your_turn():
        reply = json.loads(game.bot_step())
        if not reply["ok"]:
            raise RuntimeError(reply["error"])
    v = json.loads(game.view())
    return {
        "bots": bots,
        "seed": seed,
        "your_turn": v["your_turn"],
        "over": v["over"],
        "moves": v["moves"],
        "outlines": expected_outlines(),
        "log": json.loads(game.log_summary()),
    }


def check_normal_play(base: str, seed: int, chrome: str, timeout: float) -> dict:
    """Open the page normally for each kind of bot and compare its opening
    with Python's. Returns {kind: {"browser", "python", "same"}}."""
    found = {}
    for kind in TABLE_KINDS:
        bots = "" if kind == "random" else f"&bots={kind}"
        url = f"{base}/?seed={seed}{bots}"
        print(f"Opening {url} for normal play…", flush=True)
        try:
            browser = run_page(url, chrome, timeout, want="ready")
        except (RuntimeError, TimeoutError) as err:
            browser = {"error": str(err)}
        python = python_opening(seed, kind)
        found[kind] = {"browser": browser, "python": python, "same": browser == python}
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0, help="the deal to play and compare (default 0)")
    parser.add_argument("--bots", default="random", choices=TABLE_KINDS, help="the bots in the other five seats (default random)")
    parser.add_argument("--chrome", default=CHROME, help="path to Google Chrome")
    parser.add_argument("--timeout", type=float, default=300, help="seconds to wait for the page (default 300)")
    parser.add_argument("--out", type=Path, help="where to save the result (default runs/browser_check.json, "
                        "or runs/browser_check-<bots>.json)")
    args = parser.parse_args()
    if args.out is None:
        args.out = ROOT / "runs" / ("browser_check.json" if args.bots == "random" else f"browser_check-{args.bots}.json")

    build(ROOT)
    server = make_server(port=0, quiet=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    bots = "" if args.bots == "random" else f"&bots={args.bots}"
    url = f"http://127.0.0.1:{server.server_address[1]}/?seed={args.seed}{bots}&check=1&animations=0"
    print(f"Opening {url} in headless Chrome (Pyodide downloads from the CDN, so this needs the internet)…", flush=True)
    try:
        browser = run_page(url, args.chrome, args.timeout)
        normal = check_normal_play(f"http://127.0.0.1:{server.server_address[1]}", args.seed, args.chrome, args.timeout)
    finally:
        server.shutdown()
        server.server_close()

    print("Playing the same games in Python…", flush=True)
    game = autoplay_game(args.seed, bots=args.bots, autoplay="random")
    log = json.loads(game.log())
    replay = check_log(log)
    python = {
        "bots": args.bots,
        "result": seed_result(args.seed, args.bots),
        "human_game_result": json.loads(game.view())["result"],
        "log": {
            "actions": len(log["actions"]),
            "sha256": log_digest(log),
            "replay_same_state": replay["same_state"],
            "replay_same_result": replay["same_result"],
        },
        "speed": json.loads(speed_test(SPEED_FIRST_SEED, SPEED_GAMES)),
        "versions": json.loads(versions()),
    }
    python["speed"]["moves_per_second"] = round(python["speed"]["moves"] / python["speed"]["seconds"])

    same_bots = browser.get("bots") == args.bots
    same_game = browser["result"] == python["result"] == python["human_game_result"]
    same_log = browser["log"]["actions"] == python["log"]["actions"] and browser["log"]["sha256"] == python["log"]["sha256"]
    replays = all(side["log"][key] for side in (browser, python) for key in ("replay_same_state", "replay_same_result"))
    batch_b, batch_p = browser["speed"]["results"], python["speed"]["results"]
    different = [b["seed"] for b, p in zip(batch_b, batch_p) if b != p]
    same_batch = len(batch_b) == len(batch_p) and not different
    animations_off = browser.get("animations") is False
    outlines = expected_outlines()
    same_outlines = browser.get("outlines") == outlines

    def show(label, b, p):
        print(f"  {label:<21}{b:<38}{p}")

    r_b, r_p = browser["result"], python["result"]
    v_b, v_p = browser["versions"], python["versions"]
    print()
    show(f"Seed {args.seed}", "Browser", "Python")
    show("Bots", str(browser.get("bots")), args.bots)
    show("", f"Pyodide {v_b['pyodide']}, Python {v_b['python']},", f"Python {v_p['python']},")
    show("", f"numpy {v_b['numpy']}", f"numpy {v_p['numpy']}")
    show("Winner", str(r_b["winner"]), str(r_p["winner"]))
    show("Finishing order", ", ".join(map(str, r_b["finishing_order"])), ", ".join(map(str, r_p["finishing_order"])))
    show("Turn order", ", ".join(map(str, r_b["turn_order"])), ", ".join(map(str, r_p["turn_order"])))
    show("Rounds", str(r_b["rounds"]), str(r_p["rounds"]))
    show("Turns", str(r_b["turns"]), str(r_p["turns"]))
    show("Moves", f"{r_b['moves']:,}", f"{r_p['moves']:,}")
    l_b, l_p = browser["log"], python["log"]
    show("Game log moves", f"{l_b['actions']:,}", f"{l_p['actions']:,}")
    show("Game log SHA-256", l_b["sha256"][:16] + "…", l_p["sha256"][:16] + "…")
    show("Log replays exactly", "yes" if l_b["replay_same_state"] and l_b["replay_same_result"] else "NO",
         "yes" if l_p["replay_same_state"] and l_p["replay_same_result"] else "NO")
    show("Whole game took", f"{browser['game_seconds']:.1f} s, clicked and drawn", "")
    s_b, s_p = browser["speed"], python["speed"]
    show(f"{SPEED_GAMES}-game batch", f"{s_b['moves']:,} moves in {s_b['seconds']:.2f} s", f"{s_p['moves']:,} moves in {s_p['seconds']:.2f} s")
    show("Moves per second", f"{s_b['moves_per_second']:,}", f"{s_p['moves_per_second']:,}")
    print()
    print(f"The page played {args.bots} bots, as asked: {'yes' if same_bots else 'NO'}")
    print(f"Same game for deal {args.seed}, your seat played by a RandomBot clicking the page: {'yes' if same_game else 'NO'}")
    print(f"Same game log, move for move: {'yes' if same_log else 'NO'}")
    print(f"The log replays to the same final state, in the browser and in Python: {'yes' if replays else 'NO'}")
    print(f"Same results for all {len(batch_p)} batch games (seeds {SPEED_FIRST_SEED} to {SPEED_FIRST_SEED + SPEED_GAMES - 1}): "
          f"{'yes' if same_batch else 'NO, different seeds: ' + ', '.join(map(str, different))}")
    print(f"The browser runs at {s_b['moves_per_second'] / s_p['moves_per_second']:.0%} of this machine's speed.")
    print(f"Played with the page's animations off: {'yes' if animations_off else 'NO'}")
    drawn = ", ".join(f"{c} {m}" for c, m in outlines.items()) or "none (map.json isn't complete)"
    print(f"Continent outlines as worked out from map.json ({drawn}): "
          f"{'yes' if same_outlines else 'NO: the page has ' + json.dumps(browser.get('outlines'))}")
    for kind, n in normal.items():
        b = n["browser"]
        if "error" in b:
            what = f"NO: {b['error']}"
        elif n["same"]:
            what = f"yes, {b['moves']} bot moves to your first turn, the same as in Python"
        else:
            what = f"NO: the browser got {b}, Python {n['python']}"
        print(f"Normal play against {kind} bots starts with no errors: {what}")
    normal_ok = all(n["same"] for n in normal.values())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "seed": args.seed,
                "bots": args.bots,
                "same_bots": same_bots,
                "same_game": same_game,
                "same_log": same_log,
                "log_replays": replays,
                "same_batch": same_batch,
                "animations_off": animations_off,
                "outlines": outlines,
                "same_outlines": same_outlines,
                "normal_play": normal,
                "browser": browser,
                "python": python,
            },
            indent=2,
        )
        + "\n"
    )
    out = args.out.resolve()
    print(f"Saved to {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    if not (same_bots and same_game and same_log and replays and same_batch and animations_off and same_outlines and normal_ok):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
