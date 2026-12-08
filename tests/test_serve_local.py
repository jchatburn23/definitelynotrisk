"""scripts/serve_local.py, the local-only server, and web/map.json
(CLAUDE.md section 5.2, ground rule 8).

- web/map.json is either still empty or has all 42 territory ids, each with
  x and y from 0 to 1.
- The server serves web/ and, outside it, only /private/map.png, however a
  path tries to climb out (.., %2e%2e, backslashes, links).
- POST /save-map-json writes map.json only for checked positions sent by the
  server's own pages, and the server listens on 127.0.0.1 only.
"""

from __future__ import annotations

import concurrent.futures
import http.client
import inspect
import json
import math
import os
import threading
from types import SimpleNamespace

import pytest

from engine.map_classic import TERRITORY_IDS
from scripts.serve_local import (
    HOST,
    MAP_JSON,
    MAX_BODY,
    PRIVATE_MAP_ROUTE,
    SAME_SPOT,
    SAVE_ROUTE,
    check_map_json,
    make_server,
    safe_web_path,
    write_map_json,
)

SECRET = b"SECRET: outside web/, must never be served"
PRIVATE_IMAGE = b"\x89PNG not really, but private"


def grid_positions() -> dict:
    """42 positions on a 7 x 6 grid, well apart."""
    return {tid: {"x": (i % 7 + 0.5) / 7, "y": (i // 7 + 0.5) / 6} for i, tid in enumerate(TERRITORY_IDS)}


# ---- The real web/map.json ----------------------------------------------------


def test_web_map_json_is_empty_or_complete():
    """Until the calibration is done map.json is {}; once filled, it has all
    42 ids with x and y from 0 to 1."""
    data = json.loads(MAP_JSON.read_text())
    if data == {}:
        return  # not calibrated yet
    assert set(data) == set(TERRITORY_IDS)
    for tid, pos in data.items():
        assert set(pos) == {"x", "y"}, tid
        assert 0 <= pos["x"] <= 1 and 0 <= pos["y"] <= 1, tid
    assert check_map_json(data) == data  # also: no two dots on the same spot


# ---- Checking positions ---------------------------------------------------------


def test_good_positions_pass_in_territory_order():
    data = dict(reversed(grid_positions().items()))
    clean = check_map_json(data)
    assert list(clean) == list(TERRITORY_IDS)
    assert clean["alaska"] == {"x": round(0.5 / 7, 4), "y": round(0.5 / 6, 4)}


def test_the_edges_of_the_image_are_allowed():
    data = grid_positions()
    data["alaska"] = {"x": 0, "y": 0}
    data["eastern_australia"] = {"x": 1.0, "y": 1}
    assert check_map_json(data)["eastern_australia"] == {"x": 1.0, "y": 1.0}


def test_a_missing_territory_is_refused():
    data = grid_positions()
    del data["japan"]
    with pytest.raises(ValueError, match="1 territories have no position: japan"):
        check_map_json(data)


def test_an_empty_map_is_refused():
    with pytest.raises(ValueError, match="42 territories have no position"):
        check_map_json({})


def test_an_unknown_id_is_refused():
    data = grid_positions()
    data["atlantis"] = {"x": 0.5, "y": 0.5}
    with pytest.raises(ValueError, match="unknown territory ids: atlantis"):
        check_map_json(data)


@pytest.mark.parametrize("data", [[], "map", None, 42])
def test_not_an_object_is_refused(data):
    with pytest.raises(ValueError, match="keyed by territory id"):
        check_map_json(data)


@pytest.mark.parametrize("value", [-0.01, 1.01, 2, "0.5", True, None, math.nan, math.inf, [0.5]])
def test_a_bad_coordinate_is_refused(value):
    data = grid_positions()
    data["peru"] = {"x": value, "y": 0.5}
    with pytest.raises(ValueError, match="peru: x must be a number from 0 to 1"):
        check_map_json(data)


@pytest.mark.parametrize("pos", [{"x": 0.5}, {"x": 0.5, "y": 0.5, "z": 0}, [0.5, 0.5], 0.5])
def test_a_bad_position_shape_is_refused(pos):
    data = grid_positions()
    data["peru"] = pos
    with pytest.raises(ValueError, match="peru: needs exactly x and y"):
        check_map_json(data)


def test_two_territories_on_one_spot_are_refused():
    data = grid_positions()
    data["kamchatka"] = {"x": data["alaska"]["x"] + SAME_SPOT / 2, "y": data["alaska"]["y"]}
    with pytest.raises(ValueError, match="alaska and kamchatka are at almost the same spot"):
        check_map_json(data)


def test_written_map_json_is_one_territory_per_line(tmp_path):
    path = tmp_path / "map.json"
    clean = check_map_json(grid_positions())
    write_map_json(path, clean)
    assert json.loads(path.read_text()) == clean
    lines = path.read_text().splitlines()
    assert lines[0] == "{" and lines[-1] == "}" and len(lines) == 44
    assert lines[1].startswith('  "alaska": {"x": ')
    assert list(tmp_path.iterdir()) == [path]  # no temporary file left behind


# ---- Paths --------------------------------------------------------------------

TRICKS = [
    "/../CLAUDE.md",
    "/..%2fCLAUDE.md",
    "/%2e%2e/CLAUDE.md",
    "/%2E%2E%2FCLAUDE.md",
    "/py/../../CLAUDE.md",
    "/py/%2e%2e/%2e%2e/CLAUDE.md",
    "/./../CLAUDE.md",
    "//..//CLAUDE.md",
    "/..\\CLAUDE.md",
    "/%5c..%5cCLAUDE.md",
    "/..%5cCLAUDE.md",
    "/%00/../CLAUDE.md",
    "/../../outside.txt",
    "/%2e%2e/%2e%2e/outside.txt",
    "/../runs/log.txt",
    "/../assets/private/map_source.webp",
    "/private/../../CLAUDE.md",
    "/private/%2e%2e/%2e%2e/CLAUDE.md",
    "/private/map.png/../map_source.webp",
    "/private/map_source.webp",
    "/private/",
    "/linked.md",
    "/runs_link/log.txt",
]


def test_ordinary_paths_stay_in_web(tmp_path):
    web = tmp_path / "web"
    (web / "py").mkdir(parents=True)
    root = web.resolve()
    assert safe_web_path(web, "/") == root
    assert safe_web_path(web, "/index.html") == root / "index.html"
    assert safe_web_path(web, "/py/./engine/game.py") == root / "py" / "engine" / "game.py"
    assert safe_web_path(web, "/a%20b.js") == root / "a b.js"
    assert safe_web_path(web, "/%252e%252e/x") == root / "%2e%2e" / "x"  # encoded twice: just an odd name


@pytest.mark.parametrize("path", [t for t in TRICKS if not t.startswith(("/private/map_source", "/private/", "/linked", "/runs_link"))])
def test_paths_that_climb_out_are_refused(tmp_path, path):
    assert safe_web_path(tmp_path / "web", path) is None


@pytest.mark.parametrize("path", ["/py/../index.html", "/py/%2e%2e/index.html", "/py/..%2findex.html"])
def test_any_dot_dot_is_refused_even_inside_web(tmp_path, path):
    """Stricter than needed, on purpose: no path with .. is ever tidied and served."""
    (tmp_path / "web" / "py").mkdir(parents=True)
    assert safe_web_path(tmp_path / "web", path) is None


def test_links_out_of_web_are_refused(tmp_path):
    web = tmp_path / "web"
    web.mkdir()
    (tmp_path / "secret.txt").write_bytes(SECRET)
    os.symlink(tmp_path / "secret.txt", web / "linked.txt")
    os.symlink(tmp_path, web / "up")
    assert safe_web_path(web, "/linked.txt") is None
    assert safe_web_path(web, "/up/secret.txt") is None


# ---- The server -----------------------------------------------------------------


@pytest.fixture(scope="module")
def server_site(tmp_path_factory):
    """One server for the whole module (starting and stopping one per test is slow)."""
    tmp_path = tmp_path_factory.mktemp("site")
    project = tmp_path / "project"
    web = project / "web"
    (web / "py" / "engine").mkdir(parents=True)
    (web / "index.html").write_text("<p>the game</p>")
    (web / "app.js").write_text("// app")
    (web / "py" / "engine" / "game.py").write_text("X = 1\n")
    (web / "map.json").write_text("{}\n")
    (project / "CLAUDE.md").write_bytes(SECRET)
    (project / "assets" / "private").mkdir(parents=True)
    (project / "assets" / "private" / "map.png").write_bytes(PRIVATE_IMAGE)
    (project / "assets" / "private" / "map_source.webp").write_bytes(SECRET)
    (project / "runs").mkdir()
    (project / "runs" / "log.txt").write_bytes(SECRET)
    (tmp_path / "outside.txt").write_bytes(SECRET)
    os.symlink(project / "CLAUDE.md", web / "linked.md")
    os.symlink(project / "runs", web / "runs_link")
    server = make_server(
        port=0,
        web_dir=web,
        private_map=project / "assets" / "private" / "map.png",
        map_json=web / "map.json",
        quiet=True,
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SimpleNamespace(server=server, port=server.server_address[1], web=web, project=project)
    server.shutdown()
    server.server_close()


@pytest.fixture
def site(server_site):
    """The shared server, with map.json emptied and the private map put back before each test."""
    (server_site.web / "map.json").write_text("{}\n")
    (server_site.project / "assets" / "private" / "map.png").write_bytes(PRIVATE_IMAGE)
    return server_site


def ask(site, method, path, body=None, headers=None):
    """Send a request exactly as written (no tidying of the path)."""
    conn = http.client.HTTPConnection(HOST, site.port, timeout=10)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        response = conn.getresponse()
        return response.status, response.read(), response
    finally:
        conn.close()


def test_listens_on_127_0_0_1_only(site):
    assert site.server.server_address[0] == "127.0.0.1"
    assert "host" not in inspect.signature(make_server).parameters  # deliberately not configurable


def test_many_requests_at_once_all_get_an_answer(site):
    # The page fetches its Python files all at once; with Python's default
    # queue of 5 waiting connections one was sometimes refused.
    assert site.server.request_queue_size >= 64
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        statuses = list(pool.map(lambda _: ask(site, "GET", "/")[0], range(48)))
    assert statuses == [200] * 48


def test_serves_the_files_in_web(site):
    assert ask(site, "GET", "/")[:2] == (200, b"<p>the game</p>")
    assert ask(site, "GET", "/app.js")[:2] == (200, b"// app")
    assert ask(site, "GET", "/py/engine/game.py")[:2] == (200, b"X = 1\n")
    assert ask(site, "GET", "/missing.js")[0] == 404


def test_serves_the_private_map_and_nothing_else_private(site):
    status, body, response = ask(site, "GET", PRIVATE_MAP_ROUTE)
    assert (status, body) == (200, PRIVATE_IMAGE)
    assert response.getheader("Content-Type") == "image/png"
    status, body, _ = ask(site, "HEAD", PRIVATE_MAP_ROUTE)
    assert (status, body) == (200, b"")


def test_a_missing_private_map_is_a_404(site):
    (site.project / "assets" / "private" / "map.png").unlink()
    assert ask(site, "GET", PRIVATE_MAP_ROUTE)[0] == 404


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize("path", TRICKS + ["http://127.0.0.1/../CLAUDE.md"])
def test_never_serves_anything_outside_web(site, method, path):
    status, body, _ = ask(site, method, path)
    assert status in (400, 403, 404), f"{path} gave {status}"
    assert SECRET not in body


def test_other_hosts_are_refused(site):
    """A web page elsewhere can't reach the server by pointing a name at 127.0.0.1."""
    assert ask(site, "GET", "/", headers={"Host": f"evil.example:{site.port}"})[0] == 403
    assert ask(site, "GET", PRIVATE_MAP_ROUTE, headers={"Host": "evil.example"})[0] == 403
    assert ask(site, "GET", "/", headers={"Host": f"localhost:{site.port}"})[0] == 200


# ---- Saving map.json ----------------------------------------------------------


def save(site, data, content_type="application/json", origin=None, path=SAVE_ROUTE, host=None):
    body = data if isinstance(data, bytes) else json.dumps(data).encode()
    headers = {"Content-Type": content_type}
    if origin:
        headers["Origin"] = origin
    if host:
        headers["Host"] = host
    status, reply, _ = ask(site, "POST", path, body=body, headers=headers)
    return status, json.loads(reply) if reply.startswith(b"{") else reply


def test_saving_good_positions_writes_map_json(site):
    status, reply = save(site, grid_positions(), origin=f"http://127.0.0.1:{site.port}")
    assert (status, reply) == (200, {"ok": True, "saved": 42})
    assert json.loads((site.web / "map.json").read_text()) == check_map_json(grid_positions())


def test_saving_from_localhost_works_too(site):
    status, _ = save(site, grid_positions(), origin=f"http://localhost:{site.port}", host=f"localhost:{site.port}")
    assert status == 200


@pytest.mark.parametrize(
    "case",
    [
        dict(data={"alaska": {"x": 0.5, "y": 0.5}}, status=400),
        dict(data=b"{not json", status=400),
        dict(data=b"\xff\xfe", status=400),
        dict(data="positions", status=400),
        dict(content_type="text/plain", status=415),
        dict(origin="https://evil.example", status=403),
        dict(origin="http://127.0.0.1:1", status=403),
        dict(host="evil.example", status=403),
        dict(path="/map.json", status=404),
        dict(path="/save-map-json/../index.html", status=404),
    ],
)
def test_bad_saves_change_nothing(site, case):
    before = {p: p.read_bytes() for p in site.web.rglob("*") if p.is_file()}
    case = dict(case)
    expected = case.pop("status")
    data = case.pop("data", grid_positions())
    status, reply = save(site, data, **case)
    assert status == expected
    if isinstance(reply, dict):
        assert reply["ok"] is False and reply["error"]
    assert {p: p.read_bytes() for p in site.web.rglob("*") if p.is_file()} == before


def test_a_huge_save_is_refused(site):
    status, reply = save(site, b"{" + b" " * MAX_BODY + b"}")
    assert status == 413
    assert (site.web / "map.json").read_text() == "{}\n"


def test_the_save_route_is_not_a_file(site):
    assert ask(site, "GET", SAVE_ROUTE)[0] == 404
