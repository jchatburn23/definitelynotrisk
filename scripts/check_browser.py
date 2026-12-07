"""Check the web page plays the same games as Python, in headless Chrome.

1. Rebuilds web/py/ (scripts/build_web.py).
2. Serves web/ on a free local port and opens the page in Google Chrome
   with no window. The page plays game SEED, then the 20-game speed batch,
   and logs its result to the browser console.
3. Plays the same games in Python here (scripts/seed_result.py) and checks
   that every game has the same winner, finishing order and length.
4. Prints moves per second in the browser and on this machine, and saves
   everything to runs/browser_check.json.

Needs Google Chrome and an internet connection (Pyodide comes from the
jsDelivr CDN). Run it from the project folder:

    python scripts/check_browser.py            # seed 0
    python scripts/check_browser.py --seed 7
"""

from __future__ import annotations

import argparse
import functools
import http.server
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

from bridge import speed_test, versions  # noqa: E402
from build_web import build  # noqa: E402
from seed_result import SPEED_FIRST_SEED, SPEED_GAMES, seed_result  # noqa: E402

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


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002 (the name http.server uses)
        pass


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
    parser.add_argument("--seed", type=int, default=0, help="the game to show and compare (default 0)")
    parser.add_argument("--chrome", default=CHROME, help="path to Google Chrome")
    parser.add_argument("--timeout", type=float, default=300, help="seconds to wait for the page (default 300)")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "browser_check.json", help="where to save the result")
    args = parser.parse_args()

    build(ROOT)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(QuietHandler, directory=str(WEB)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/?seed={args.seed}&delay=0"
    print(f"Opening {url} in headless Chrome (Pyodide downloads from the CDN, so this needs the internet)…", flush=True)
    try:
        browser = run_page(url, args.chrome, args.timeout)
    finally:
        server.shutdown()

    print("Playing the same games in Python…", flush=True)
    python = {
        "result": seed_result(args.seed),
        "speed": json.loads(speed_test(SPEED_FIRST_SEED, SPEED_GAMES)),
        "versions": json.loads(versions()),
    }
    python["speed"]["moves_per_second"] = round(python["speed"]["moves"] / python["speed"]["seconds"])

    same_game = browser["result"] == python["result"]
    batch_b, batch_p = browser["speed"]["results"], python["speed"]["results"]
    different = [b["seed"] for b, p in zip(batch_b, batch_p) if b != p]
    same_batch = len(batch_b) == len(batch_p) and not different

    def show(label, b, p):
        print(f"  {label:<18}{b:<38}{p}")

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
    s_b, s_p = browser["speed"], python["speed"]
    show(f"{SPEED_GAMES}-game batch", f"{s_b['moves']:,} moves in {s_b['seconds']:.2f} s", f"{s_p['moves']:,} moves in {s_p['seconds']:.2f} s")
    show("Moves per second", f"{s_b['moves_per_second']:,}", f"{s_p['moves_per_second']:,}")
    print()
    print(f"Same game for seed {args.seed}: {'yes' if same_game else 'NO'}")
    print(f"Same results for all {len(batch_p)} batch games (seeds {SPEED_FIRST_SEED} to {SPEED_FIRST_SEED + SPEED_GAMES - 1}): "
          f"{'yes' if same_batch else 'NO, different seeds: ' + ', '.join(map(str, different))}")
    print(f"The browser runs at {s_b['moves_per_second'] / s_p['moves_per_second']:.0%} of this machine's speed.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "seed": args.seed,
                "same_game": same_game,
                "same_batch": same_batch,
                "browser": browser,
                "python": python,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved to {args.out.relative_to(ROOT)}")
    if not (same_game and same_batch):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
