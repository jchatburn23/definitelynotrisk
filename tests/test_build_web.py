"""The web page's Python (CLAUDE.md section 5.2, ground rules 1, 3 and 8).

- scripts/build_web.py copies every engine and bot file into web/py/, plus
  model files once there are any, and never anything from assets/private/
  or runs/, even through a link. The private map images are git-ignored and
  never end up anywhere in web/.
- web/bridge.py, which the page runs, plays exactly the game that
  play_game and scripts/seed_result.py play for the same seed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bots.random_bot import RandomBot, random_bots
from engine.game import finishing_order, new_game, play_game, winner
from engine.map_classic import CONTINENT_NAMES, NUM_TERRITORIES, TERRITORY_CONTINENT, TERRITORY_IDS, TERRITORY_NAMES
from engine.rules import RuleSet
from scripts.build_web import MANIFEST, BuildError, build
from scripts.check_browser import parse_console_line
from scripts.seed_result import seed_result
from web.bridge import RandomGame, speed_test, territories

ROOT = Path(__file__).resolve().parent.parent
SECRET = b"PRIVATE: must never reach web/py"
PRIVATE = ROOT / "assets" / "private"


def files_in(folder: Path) -> set[str]:
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}


# ---- The real project ------------------------------------------------------


@pytest.fixture(scope="module")
def real_build(tmp_path_factory):
    out = tmp_path_factory.mktemp("web") / "py"
    return out, build(ROOT, out)


def test_copies_every_engine_and_bot_file(real_build):
    out, manifest = real_build
    on_disk = {
        p.relative_to(ROOT).as_posix()
        for folder in ("engine", "bots")
        for p in (ROOT / folder).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith(".")
    }
    python_files = {p.relative_to(ROOT).as_posix() for folder in ("engine", "bots") for p in (ROOT / folder).rglob("*.py")}
    assert python_files and python_files <= on_disk
    assert on_disk <= set(manifest["files"])
    for rel in manifest["files"]:
        assert (out / rel).read_bytes() == (ROOT / rel).read_bytes(), f"{rel} isn't an exact copy"


def test_manifest_lists_exactly_the_copied_files(real_build):
    out, manifest = real_build
    assert files_in(out) == set(manifest["files"]) | {MANIFEST}
    assert manifest["files"] == sorted(manifest["files"])
    assert json.loads((out / MANIFEST).read_text()) == manifest


def test_copies_nothing_from_anywhere_else(real_build):
    _, manifest = real_build
    for rel in manifest["files"]:
        top = rel.split("/")[0]
        assert top in ("engine", "bots", "models"), rel
        assert "__pycache__" not in rel and not rel.endswith((".pyc", ".pyo"))
        assert not any(part.startswith(".") for part in rel.split("/")), rel
        assert (ROOT / rel).resolve().is_relative_to((ROOT / top).resolve()), f"{rel} links outside {top}/"
    assert "models/README.md" not in manifest["files"]


def test_the_copy_runs_on_its_own(real_build):
    """The copied files are enough to play a game, with nothing from the project folder."""
    out, _ = real_build
    code = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "import numpy as np, engine, bots\n"
        "from pathlib import Path\n"
        "assert Path(engine.__file__).is_relative_to(sys.argv[1]) and Path(bots.__file__).is_relative_to(sys.argv[1])\n"
        "from bots.random_bot import random_bots\n"
        "from engine.game import play_game, winner, finishing_order\n"
        "from engine.rules import RuleSet\n"
        "state, moves = play_game(RuleSet(), random_bots(3, 6), np.random.default_rng(3))\n"
        "print(winner(state), finishing_order(state), moves)\n"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code, str(out)], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    state, moves = play_game(RuleSet(), random_bots(3, 6), np.random.default_rng(3))
    assert done.stdout.strip() == f"{winner(state)} {finishing_order(state)} {moves}"


def private_files() -> list[Path]:
    return [p for p in PRIVATE.rglob("*") if p.is_file() and p.name != ".DS_Store"] if PRIVATE.exists() else []


def test_the_real_build_holds_nothing_from_assets_private(real_build):
    out, manifest = real_build
    assert not any(f.endswith((".png", ".webp", ".jpg", ".jpeg")) for f in manifest["files"])
    for private in private_files():
        data = private.read_bytes()
        for rel in manifest["files"]:
            assert (out / rel).read_bytes() != data, f"{rel} is a copy of {private.relative_to(ROOT)}"


def test_no_copy_of_a_private_file_anywhere_in_web():
    """The map screenshot is served from assets/private/ by serve_local.py, never copied into web/."""
    sizes = {}
    for private in private_files():
        sizes.setdefault(private.stat().st_size, []).append(private)
    for path in (ROOT / "web").rglob("*"):
        if path.is_file() and path.stat().st_size in sizes:
            for private in sizes[path.stat().st_size]:
                assert path.read_bytes() != private.read_bytes(), f"{path.relative_to(ROOT)} is a copy of {private.name}"


@pytest.mark.parametrize("path", ["assets/private/map.png", "assets/private/map_source.webp", "assets/private/any.png"])
def test_private_images_are_git_ignored(path):
    done = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT)
    assert done.returncode == 0, f"{path} isn't git-ignored"


def test_nothing_private_is_tracked_by_git():
    done = subprocess.run(["git", "ls-files", "assets/private", "runs", "web/py"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout == ""


# ---- A made-up project with private files -----------------------------------


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    files = {
        "engine/__init__.py": b"",
        "engine/rules.py": b"X = 1\n",
        "engine/data/borders.json": b"[]\n",
        "engine/__pycache__/rules.cpython-312.pyc": b"cache",
        "engine/__pycache__/notes.json": b"cache",  # a cache folder is skipped whatever is in it
        "engine/.DS_Store": b"mac",
        "bots/.cache/scores.json": b"hidden",  # so is a hidden folder
        "bots/__init__.py": b"",
        "bots/random_bot.py": b"Y = 2\n",
        "models/README.md": b"# models\n",
        "models/champion.json": b"{}\n",
        "models/net.npz": b"weights",
        "assets/private/map.png": SECRET,
        "assets/private/map_source.webp": SECRET,
        "runs/checkpoint.npz": SECRET,
        "runs/log.txt": SECRET,
    }
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    return root


def test_copies_engine_bots_and_model_files_only(project):
    manifest = build(project, project / "web" / "py")
    assert manifest["files"] == [
        "bots/__init__.py",
        "bots/random_bot.py",
        "engine/__init__.py",
        "engine/data/borders.json",
        "engine/rules.py",
        "models/champion.json",
        "models/net.npz",
    ]
    out = project / "web" / "py"
    for path in out.rglob("*"):
        if path.is_file():
            assert path.read_bytes() != SECRET, f"{path} holds private data"


def test_no_models_folder_is_fine(project):
    for path in (project / "models").iterdir():
        path.unlink()
    (project / "models").rmdir()
    manifest = build(project, project / "web" / "py")
    assert not any(f.startswith("models/") for f in manifest["files"])


@pytest.mark.parametrize("target", ["assets/private/map.png", "runs/checkpoint.npz"])
@pytest.mark.parametrize("link", ["engine/map.png", "bots/stolen.py", "models/stolen.npz", "engine/data/x.json"])
def test_a_link_into_a_private_folder_stops_the_build(project, target, link):
    os.symlink(project / target, project / link)
    with pytest.raises(BuildError, match=r"assets/private/|runs/"):
        build(project, project / "web" / "py")
    assert not (project / "web" / "py").exists()


@pytest.mark.parametrize("target", ["assets/private", "runs"])
def test_a_linked_folder_stops_the_build(project, target):
    os.symlink(project / target, project / "engine" / "extra")
    with pytest.raises(BuildError, match="is a link"):
        build(project, project / "web" / "py")


def test_a_source_folder_that_is_a_link_stops_the_build(project):
    for path in (project / "models").iterdir():
        path.unlink()
    (project / "models").rmdir()
    os.symlink(project / "runs", project / "models")
    with pytest.raises(BuildError, match="is a link"):
        build(project, project / "web" / "py")


def test_a_link_outside_the_project_stops_the_build(project, tmp_path):
    outside = tmp_path / "elsewhere.json"
    outside.write_bytes(SECRET)
    os.symlink(outside, project / "models" / "elsewhere.json")
    with pytest.raises(BuildError, match="outside the project"):
        build(project, project / "web" / "py")


def test_a_rebuild_starts_from_scratch(project):
    out = project / "web" / "py"
    build(project, out)
    (out / "engine" / "old_module.py").write_text("stale")
    (project / "engine" / "rules.py").write_bytes(b"X = 99\n")
    build(project, out)
    assert not (out / "engine" / "old_module.py").exists()
    assert (out / "engine" / "rules.py").read_bytes() == b"X = 99\n"


def test_wont_delete_a_folder_it_didnt_make(project):
    out = project / "web" / "py"
    out.mkdir(parents=True)
    (out / "notes.txt").write_text("mine")
    with pytest.raises(BuildError, match="won't delete"):
        build(project, out)
    assert (out / "notes.txt").read_text() == "mine"


def test_an_empty_output_folder_is_fine(project):
    out = project / "web" / "py"
    out.mkdir(parents=True)
    assert build(project, out)["files"]


def test_a_refused_build_leaves_the_last_build_alone(project):
    out = project / "web" / "py"
    first = build(project, out)
    os.symlink(project / "runs" / "log.txt", project / "bots" / "log.txt")
    with pytest.raises(BuildError):
        build(project, out)
    assert files_in(out) == set(first["files"]) | {MANIFEST}


# ---- web/bridge.py plays the same game as Python ----------------------------


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_bridge_plays_the_same_game_as_play_game(seed):
    game = RandomGame(seed)
    start = json.loads(game.start_frame())
    rows = []
    while not game.over():
        rows.append(json.loads(game.play_round()))
    rules = RuleSet()
    state, moves = play_game(rules, random_bots(seed, rules.num_players), np.random.default_rng(seed))
    assert game.state == state
    assert game.moves == moves
    assert json.loads(game.result()) == seed_result(seed)

    assert [r["round"] for r in rows] == list(range(1, state.round + 1))
    assert [r["over"] for r in rows] == [False] * (len(rows) - 1) + [True]
    assert rows[-1]["territories"] == state.territory_counts().tolist()
    assert rows[-1]["armies"] == state.army_counts().tolist()
    assert rows[-1]["owners"] == state.owners.tolist()
    assert rows[-1]["territory_armies"] == state.armies.tolist()

    first = new_game(rules, np.random.default_rng(seed))
    assert start["round"] == 0 and start["over"] is False
    assert start["owners"] == first.owners.tolist()
    assert start["territory_armies"] == first.armies.tolist()
    assert start["players_left"] == rules.num_players
    for before, after in zip(rows, rows[1:]):
        assert after["players_left"] <= before["players_left"]
    for r in [start] + rows:
        assert len(r["owners"]) == len(r["territory_armies"]) == NUM_TERRITORIES
        assert all(a >= 1 for a in r["territory_armies"])
        assert r["territories"] == [r["owners"].count(seat) for seat in range(rules.num_players)]
        assert r["armies"] == [
            sum(a for o, a in zip(r["owners"], r["territory_armies"]) if o == seat) for seat in range(rules.num_players)
        ]
        assert sum(r["territories"]) == NUM_TERRITORIES
        assert r["players_left"] == sum(t > 0 for t in r["territories"])
        assert all(a >= t for a, t in zip(r["armies"], r["territories"]))


def test_bridge_result_matches_seed_result_fields():
    rules = RuleSet()
    state, moves = play_game(rules, random_bots(5, rules.num_players), np.random.default_rng(5))
    assert seed_result(5) == {
        "seed": 5,
        "winner": winner(state),
        "finishing_order": finishing_order(state),
        "turn_order": list(state.turn_order),
        "rounds": state.round,
        "turns": state.turn,
        "moves": moves,
    }


def test_territories_come_from_the_engine():
    """The pages take every territory name from here, in index order."""
    listed = json.loads(territories())
    assert [t["id"] for t in listed] == list(TERRITORY_IDS)
    assert [t["name"] for t in listed] == list(TERRITORY_NAMES)
    assert [t["continent"] for t in listed] == [CONTINENT_NAMES[c] for c in TERRITORY_CONTINENT]
    assert listed[TERRITORY_IDS.index("new_guinea")]["name"] == "Papua New Guinea"


def test_no_result_before_the_end():
    with pytest.raises(ValueError, match="isn't over"):
        RandomGame(0).result()


def test_speed_test_plays_the_same_games():
    speed = json.loads(speed_test(2, 3))
    assert speed["games"] == 3
    assert speed["results"] == [seed_result(s) for s in (2, 3, 4)]
    assert speed["moves"] == sum(r["moves"] for r in speed["results"])
    assert speed["seconds"] > 0


def test_random_bots_are_seeded_as_random_games_always_was():
    """game i's bots use SeedSequence(i).spawn(n), as in scripts/random_games.py."""
    bots = random_bots(11, 6)
    assert all(isinstance(b, RandomBot) for b in bots)
    expected = [np.random.default_rng(s).integers(1 << 62) for s in np.random.SeedSequence(11).spawn(6)]
    assert [b.rng.integers(1 << 62) for b in bots] == expected


# ---- scripts/check_browser.py reads the page's console ----------------------


def test_reads_the_result_from_chromes_log():
    payload = {"result": {"seed": 0, "winner": 0, "finishing_order": [0, 5, 2]}, "speed": None}
    line = (
        '[78930:2822182:1207/213850.132693:INFO:CONSOLE:252] "RESULT_JSON '
        + json.dumps(payload, separators=(",", ":"))
        + '", source: http://127.0.0.1:8765/app.js (252)\n'
    )
    assert parse_console_line(line) == ("result", payload)


def test_reads_an_error_from_chromes_log():
    line = '[1:2:3:ERROR:CONSOLE:120] "PAGE_ERROR web/py/manifest.json is missing", source: http://x/app.js (120)\n'
    assert parse_console_line(line) == ("error", "web/py/manifest.json is missing")


def test_ignores_other_log_lines():
    assert parse_console_line('[1:2:3:INFO:CONSOLE:1] "Loading numpy", source: https://cdn (1)') is None
