"""Check the game page plays the same game as Python, in headless Chrome.

1. Rebuilds web/py/ (scripts/build_web.py).
2. Serves web/ on a free local port with scripts/serve_local.py and opens
   the page in Google Chrome with no window, in check mode (?check=1), with
   the animations off (?animations=0), as nothing is watching. There
   a RandomBot chooses each of your moves through the whole game of deal
   SEED, and the page makes it the way you would: clicking the highlighted
   markers and the buttons and setting the sliders, which send the JSON moves
   to bridge.HumanGame. A move it can't click, or that comes out as anything
   but that move, stops the check. The page then replays its own game log,
   times the 20-game speed batch, and logs its result to the browser console.
3. Plays the same game in Python here (bridge.autoplay_game) and checks
   that the browser's game has the same result as scripts/seed_result.py,
   the very same game log (same moves and the same SHA-256 fingerprint),
   and that the log replays to the same final state on both sides. Checks
   every game of the speed batch too.
4. Prints moves per second in the browser and on this machine, and saves
   everything to runs/browser_check.json.

Needs Google Chrome and an internet connection (Pyodide comes from the
jsDelivr CDN). Run it from the project folder:

    python scripts/check_browser.py            # deal 0
    python scripts/check_browser.py --seed 7
"""

from __future__ import annotations

import argparse
import json
import queue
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

from bridge import autoplay_game, check_log, log_digest, speed_test, versions  # noqa: E402
from build_web import build  # noqa: E402
from seed_result import SPEED_FIRST_SEED, SPEED_GAMES, seed_result  # noqa: E402
from serve_local import make_server  # noqa: E402

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
RESULT_TAG = "RESULT_JSON "
ERROR_TAG = "PAGE_ERROR "


def parse_console_line(line: str):
    """Pick the page's result or error out of one line of Chrome's log.

    Chrome logs ``console.log("RESULT_JSON {...}")`` as
    ``[...:INFO:CONSOLE:252] "RESULT_JSON {...}", source: http://... (252)``.
    Returns ``("result", dict)``, ``("error", message)`` or None.
    """
    for tag, kind in ((RESULT_TAG, "result"), (ERROR_TAG, "error")):
        if tag in line:
            text = line.split(tag, 1)[1]
            end = text.rfind('", source:')
            text = text[:end] if end != -1 else text.rstrip()
            return (kind, json.loads(text)) if kind == "result" else (kind, text)
    return None


def run_page(url: str, chrome: str, timeout: float) -> dict:
    """Open ``url`` in headless Chrome and wait for the page's result."""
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
                if found and found[0] == "result":
                    return found[1]
                if found and found[0] == "error":
                    raise RuntimeError(f"the page reported an error: {found[1]}")
        finally:
            chrome_process.terminate()
            try:
                chrome_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                chrome_process.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0, help="the deal to play and compare (default 0)")
    parser.add_argument("--chrome", default=CHROME, help="path to Google Chrome")
    parser.add_argument("--timeout", type=float, default=300, help="seconds to wait for the page (default 300)")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "browser_check.json", help="where to save the result")
    args = parser.parse_args()

    build(ROOT)
    server = make_server(port=0, quiet=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/?seed={args.seed}&check=1&animations=0"
    print(f"Opening {url} in headless Chrome (Pyodide downloads from the CDN, so this needs the internet)…", flush=True)
    try:
        browser = run_page(url, args.chrome, args.timeout)
    finally:
        server.shutdown()
        server.server_close()

    print("Playing the same games in Python…", flush=True)
    game = autoplay_game(args.seed)
    log = json.loads(game.log())
    replay = check_log(log)
    python = {
        "result": seed_result(args.seed),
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

    same_game = browser["result"] == python["result"] == python["human_game_result"]
    same_log = browser["log"]["actions"] == python["log"]["actions"] and browser["log"]["sha256"] == python["log"]["sha256"]
    replays = all(side["log"][key] for side in (browser, python) for key in ("replay_same_state", "replay_same_result"))
    batch_b, batch_p = browser["speed"]["results"], python["speed"]["results"]
    different = [b["seed"] for b, p in zip(batch_b, batch_p) if b != p]
    same_batch = len(batch_b) == len(batch_p) and not different
    animations_off = browser.get("animations") is False

    def show(label, b, p):
        print(f"  {label:<21}{b:<38}{p}")

    r_b, r_p = browser["result"], python["result"]
    v_b, v_p = browser["versions"], python["versions"]
    print()
    show(f"Seed {args.seed}", "Browser", "Python")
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
    print(f"Same game for deal {args.seed}, your seat played by clicking the page: {'yes' if same_game else 'NO'}")
    print(f"Same game log, move for move: {'yes' if same_log else 'NO'}")
    print(f"The log replays to the same final state, in the browser and in Python: {'yes' if replays else 'NO'}")
    print(f"Same results for all {len(batch_p)} batch games (seeds {SPEED_FIRST_SEED} to {SPEED_FIRST_SEED + SPEED_GAMES - 1}): "
          f"{'yes' if same_batch else 'NO, different seeds: ' + ', '.join(map(str, different))}")
    print(f"The browser runs at {s_b['moves_per_second'] / s_p['moves_per_second']:.0%} of this machine's speed.")
    print(f"Played with the page's animations off: {'yes' if animations_off else 'NO'}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "seed": args.seed,
                "same_game": same_game,
                "same_log": same_log,
                "log_replays": replays,
                "same_batch": same_batch,
                "animations_off": animations_off,
                "browser": browser,
                "python": python,
            },
            indent=2,
        )
        + "\n"
    )
    out = args.out.resolve()
    print(f"Saved to {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    if not (same_game and same_log and replays and same_batch and animations_off):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
