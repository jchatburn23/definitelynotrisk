"""Copy the Python the web page needs into web/py/, with a manifest.

The page (web/index.html) loads Pyodide, reads ``web/py/manifest.json`` and
writes every file it lists into Pyodide's file system, so ``import engine``
works in the browser just as it does on the Mac (CLAUDE.md section 5.2).

What's copied:

- every file in ``engine/`` and ``bots/``, except Python caches and hidden
  files such as ``.DS_Store``;
- from ``models/``, only model files (``.json`` weights and ``.npz``
  networks), so its README stays behind until there's a model to ship.

What's never copied: anything in, or linking into, ``assets/private/`` or
``runs/`` (ground rule 8), or from outside the project folder. The build
stops with an error rather than skip such a file quietly.

``web/py/`` is git-ignored and rebuilt from scratch every time. Run it from
the project folder:

    python scripts/build_web.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SOURCE_DIRS = ("engine", "bots", "models")
MODEL_SUFFIXES = (".json", ".npz")  # what ships from models/ (section 5.2)
PRIVATE_DIRS = ("assets/private", "runs")  # never copied, even through a link
SKIP_DIRS = ("__pycache__",)
SKIP_SUFFIXES = (".pyc", ".pyo")
MANIFEST = "manifest.json"


class BuildError(Exception):
    """The build found something it must not copy, or a folder it won't delete."""


def _check_safe(path: Path, root: Path) -> None:
    """Refuse a file or folder that is in, or links into, a private folder or
    anywhere outside the project."""
    real = path.resolve()
    shown = path.relative_to(root)
    for private in PRIVATE_DIRS:
        if real.is_relative_to((root / private).resolve()):
            raise BuildError(f"refusing to copy {shown}: it is in, or links into, {private}/")
    if not real.is_relative_to(root.resolve()):
        raise BuildError(f"refusing to copy {shown}: it links outside the project folder")


def collect_files(root: Path = ROOT) -> list[str]:
    """The files to copy, as sorted paths relative to ``root`` (with ``/``)."""
    root = Path(root)
    files = []
    for name in SOURCE_DIRS:
        source = root / name
        if not source.exists():
            continue
        if source.is_symlink():
            raise BuildError(f"refusing to copy {name}/: it is a link, not a folder")
        _check_safe(source, root)
        for folder, dirnames, filenames in os.walk(source):
            folder = Path(folder)
            for d in list(dirnames):
                if d in SKIP_DIRS or d.startswith("."):
                    dirnames.remove(d)
                elif (folder / d).is_symlink():
                    raise BuildError(f"refusing to copy {(folder / d).relative_to(root)}/: it is a link, not a folder")
            for f in filenames:
                path = folder / f
                if f.startswith(".") or path.suffix in SKIP_SUFFIXES:
                    continue
                if name == "models" and path.suffix not in MODEL_SUFFIXES:
                    continue
                _check_safe(path, root)
                files.append(path.relative_to(root).as_posix())
    return sorted(files)


def _commit(root: Path) -> str | None:
    """The short git commit, so the page can say which code it's running."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _clear(out: Path) -> None:
    """Delete an earlier build. Refuse any folder that doesn't look like one."""
    if not out.exists():
        return
    if not out.is_dir() or (any(out.iterdir()) and not (out / MANIFEST).is_file()):
        raise BuildError(f"won't delete {out}: it isn't empty and has no {MANIFEST} from an earlier build")
    shutil.rmtree(out)


def build(root: Path = ROOT, out: Path | None = None) -> dict:
    """Copy the files into ``out`` (default ``root/web/py``) and write the
    manifest. Returns the manifest."""
    root = Path(root)
    out = Path(out) if out is not None else root / "web" / "py"
    files = collect_files(root)  # checks everything before deleting anything
    _clear(out)
    for rel in files:
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / rel, target)
    manifest = {
        "about": "Made by scripts/build_web.py. The web page loads every file listed here into Pyodide.",
        "commit": _commit(root),
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": files,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    out = ROOT / "web" / "py"
    manifest = build(ROOT, out)
    size = sum((out / f).stat().st_size for f in manifest["files"])
    print(f"Copied {len(manifest['files'])} files ({size / 1024:.0f} KB) into {out.relative_to(ROOT)}/:")
    for f in manifest["files"]:
        print(f"  {f}")
    print(f"Manifest: {(out / MANIFEST).relative_to(ROOT)} (commit {manifest['commit']})")


if __name__ == "__main__":
    main()
