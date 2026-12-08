"""A local-only web server for working on the web page.

It is never deployed: the public site stays static with no server
(CLAUDE.md section 5.2), so this doesn't break the no-server rule. It:

- serves the files in web/, and nothing outside it, however the path is
  written (``..``, ``%2e%2e``, backslashes or links out of web/);
- serves one private file, assets/private/map.png, at /private/map.png, so
  the pages can show the app screenshot without it ever being copied into
  web/ (ground rule 8);
- accepts POST /save-map-json from the calibration page, checks the
  positions and writes web/map.json.

It listens on 127.0.0.1 only, so other computers can't reach it, and it
refuses requests sent by other websites (it checks the Host and Origin
headers). Run it from the project folder:

    python scripts/serve_local.py          # rebuilds web/py/, then serves on port 8000
    python scripts/serve_local.py --port 8001

Then open http://127.0.0.1:8000 (the game) or
http://127.0.0.1:8000/calibrate.html (the calibration page).
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import sys
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.map_classic import TERRITORY_IDS  # noqa: E402

HOST = "127.0.0.1"  # loopback only, deliberately not configurable
WEB = ROOT / "web"
PRIVATE_MAP = ROOT / "assets" / "private" / "map.png"
MAP_JSON = WEB / "map.json"
PRIVATE_MAP_ROUTE = "/private/map.png"
SAVE_ROUTE = "/save-map-json"
MAX_BODY = 64 * 1024  # 42 positions need about 2 KB
SAME_SPOT = 0.01  # two dots closer than this (fractions of the image) are a double click


# ---- Checking map.json ------------------------------------------------------


def check_map_json(data) -> dict:
    """Check map positions and return them tidied, in territory index order.

    ``data`` must have exactly the 42 territory ids as keys, each with
    ``{"x": ..., "y": ...}``: fractions of the image's width and height, from
    0 to 1. Two territories at almost the same spot are refused too, since
    that is nearly always a double click. Raises ValueError saying what's
    wrong.
    """
    if not isinstance(data, dict):
        raise ValueError("map positions must be an object keyed by territory id")
    unknown = sorted(set(data) - set(TERRITORY_IDS))
    if unknown:
        raise ValueError(f"unknown territory ids: {', '.join(map(str, unknown))}")
    missing = [t for t in TERRITORY_IDS if t not in data]
    if missing:
        more = f" and {len(missing) - 5} more" if len(missing) > 5 else ""
        raise ValueError(f"{len(missing)} territories have no position: {', '.join(missing[:5])}{more}")
    clean = {}
    for tid in TERRITORY_IDS:
        pos = data[tid]
        if not isinstance(pos, dict) or set(pos) != {"x", "y"}:
            raise ValueError(f"{tid}: needs exactly x and y, such as {{\"x\": 0.5, \"y\": 0.5}}")
        for axis in ("x", "y"):
            v = pos[axis]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1:
                raise ValueError(f"{tid}: {axis} must be a number from 0 to 1, not {v!r}")
        clean[tid] = {"x": round(float(pos["x"]), 4), "y": round(float(pos["y"]), 4)}
    for i, a in enumerate(TERRITORY_IDS):
        for b in TERRITORY_IDS[i + 1 :]:
            if math.dist(clean[a].values(), clean[b].values()) < SAME_SPOT:
                raise ValueError(f"{a} and {b} are at almost the same spot: was that a double click?")
    return clean


def write_map_json(path: Path, positions: dict) -> None:
    """Write checked positions, one territory per line, replacing the file in one go."""
    lines = [f"  {json.dumps(tid)}: {json.dumps(pos)}" for tid, pos in positions.items()]
    text = "{\n" + ",\n".join(lines) + "\n}\n" if lines else "{}\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


# ---- Paths ------------------------------------------------------------------


def safe_web_path(web_dir: Path, url_path: str) -> Path | None:
    """The file in ``web_dir`` that a URL path names, or None if it would
    lead outside ``web_dir``.

    Any ``..`` part is refused rather than tidied away, in plain or %-encoded
    form, and so are backslashes and NUL bytes. Links inside web/ that point
    outside it are refused too.
    """
    text = unquote(url_path)
    if "\x00" in text or "\\" in text:
        return None
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if ".." in parts:
        return None
    root = Path(web_dir).resolve()
    target = root.joinpath(*parts).resolve()
    if not target.is_relative_to(root):
        return None
    return target


# ---- The server -------------------------------------------------------------


class LocalHandler(SimpleHTTPRequestHandler):
    """Serves web/, /private/map.png and POST /save-map-json. The settings
    below are filled in by make_server."""

    web_dir: Path = WEB
    private_map: Path = PRIVATE_MAP
    map_json: Path = MAP_JSON
    quiet: bool = False

    # -- checks --

    def _allowed_hosts(self) -> set[str]:
        port = self.server.server_address[1]
        return {f"{HOST}:{port}", f"localhost:{port}"}

    def _host_ok(self) -> bool:
        """Refuse DNS-rebinding tricks: the browser must be talking to us by our own name."""
        return self.headers.get("Host", "") in self._allowed_hosts()

    def _origin_ok(self) -> bool:
        """Browsers send Origin with a POST. Only our own pages may save."""
        origin = self.headers.get("Origin")
        return origin is None or origin in {f"http://{h}" for h in self._allowed_hosts()}

    def _url_path(self) -> str:
        return unquote(urlsplit(self.path).path)

    # -- replies --

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")  # always pick up edits and rebuilds
        super().end_headers()

    def _reply_json(self, status: HTTPStatus, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # noqa: A002 (the name http.server uses)
        if not self.quiet:
            super().log_message(format, *args)

    # -- GET and HEAD --

    def translate_path(self, path: str) -> str:
        target = safe_web_path(self.web_dir, urlsplit(path).path)
        return str(target) if target is not None else ""  # "" can't be opened, so it gives a 404

    def _serve(self, head: bool) -> None:
        if not self._host_ok():
            self.send_error(HTTPStatus.FORBIDDEN, "Only http://127.0.0.1 or http://localhost may use this server")
            return
        if self._url_path() == PRIVATE_MAP_ROUTE:
            self._serve_private_map(head)
            return
        if safe_web_path(self.web_dir, urlsplit(self.path).path) is None:
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        if head:
            super().do_HEAD()
        else:
            super().do_GET()

    def _serve_private_map(self, head: bool) -> None:
        try:
            data = self.private_map.read_bytes()
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND, "assets/private/map.png is missing (see the README)")
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if not head:
            self.wfile.write(data)

    def do_GET(self):
        self._serve(head=False)

    def do_HEAD(self):
        self._serve(head=True)

    # -- POST --

    def do_POST(self):
        if not self._host_ok() or not self._origin_ok():
            self._reply_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "only this server's own pages may save"})
            return
        if self._url_path() != SAVE_ROUTE:
            self._reply_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"the only thing to POST to is {SAVE_ROUTE}"})
            return
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            self._reply_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"ok": False, "error": "send JSON (Content-Type: application/json)"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._reply_json(HTTPStatus.LENGTH_REQUIRED, {"ok": False, "error": "Content-Length is needed"})
            return
        if not 0 <= length <= MAX_BODY:
            self._reply_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "error": "that's far too big for map.json"})
            return
        try:
            positions = check_map_json(json.loads(self.rfile.read(length)))
        except (ValueError, UnicodeDecodeError) as err:  # bad JSON is a ValueError too
            self._reply_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(err)})
            return
        write_map_json(self.map_json, positions)
        self._reply_json(HTTPStatus.OK, {"ok": True, "saved": len(positions)})


class LocalServer(ThreadingHTTPServer):
    """A ThreadingHTTPServer that queues more waiting connections. The game
    page fetches its Python files all at once and Chrome opens 6 connections
    together. With Python's default queue of 5, 2 of 8 page loads failed
    with "Failed to fetch" on 2026-12-08; with 128, none of 28 did (a rare
    failed load can still come from the network, e.g. Pyodide's CDN)."""

    request_queue_size = 128


def make_server(
    port: int = 8000,
    web_dir: Path = WEB,
    private_map: Path = PRIVATE_MAP,
    map_json: Path = MAP_JSON,
    quiet: bool = False,
) -> ThreadingHTTPServer:
    """A server on 127.0.0.1 (port 0 picks a free port). Call serve_forever() on it."""
    web_dir = Path(web_dir).resolve()
    settings = {"web_dir": web_dir, "private_map": Path(private_map), "map_json": Path(map_json), "quiet": quiet}
    handler = type("Handler", (LocalHandler,), settings)
    return LocalServer((HOST, port), functools.partial(handler, directory=str(web_dir)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8000, help="port on 127.0.0.1 (default 8000)")
    parser.add_argument("--no-build", action="store_true", help="don't rebuild web/py/ first")
    args = parser.parse_args()

    if not args.no_build:
        sys.path.insert(0, str(ROOT / "scripts"))
        from build_web import build

        manifest = build(ROOT)
        print(f"Rebuilt web/py/ ({len(manifest['files'])} files).", flush=True)
    if not PRIVATE_MAP.is_file():
        print(f"Note: {PRIVATE_MAP.relative_to(ROOT)} is missing, so the pages will have no map image.")
    server = make_server(args.port)
    base = f"http://{HOST}:{server.server_address[1]}"
    print(f"Serving web/ on {base} (only this computer can reach it). Stop with Ctrl+C.")
    print(f"  The game:        {base}/")
    print(f"  Calibration:     {base}/calibrate.html", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
