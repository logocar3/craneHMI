"""Copy everything the crane GUI needs into one self-contained folder (e.g. for the lab PC).

  python deploy_gui.py                       # default destination below
  python deploy_gui.py D:\\lab\\igor_ident     # any other folder
  python deploy_gui.py --dry-run             # only list what would change

The destination gets the igor_ident code plus the two CHAT_SAC folders the GUI imports
(``cartpole_rl`` and ``configs``) under ``<dest>/CHAT_SAC``; ``crane_ident/hw.py`` uses that bundled
copy when it exists, so no separate CHAT_SAC folder is needed next to the destination.

Safe to rerun:
* only new or changed files are written; a destination file newer than its source (edited there) is
  kept; nothing in the destination is deleted (files that no longer
  exist here are listed);
* ``data/``, ``results/`` and ``paper/`` (recordings, calibration, outputs) are never touched;
* ``settings/rig_settings.json``: if the destination already has one, its machine-specific fields
  (``hardware_config``, ``backend``, ``theta_sign``) are kept and everything else is updated.

The script copies itself too, so it can be run again from the copy (e.g. OneDrive -> lab PC).
"""
from __future__ import annotations

import argparse
import filecmp
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
DEFAULT_DEST = Path(r"C:\Users\GC\OneDrive - Univerza v Ljubljani\igor_ident")

# igor_ident: single files and whole folders
FILES = ["igor_gui.py", "crane_gui.py", "results_gui.py", "analyze.py", "rehearse.py", "fix_dataset.py",
         "deploy_gui.py",
         "requirements.txt", "README.md"]
DIRS = ["crane_ident", "protocols", "docs"]
# CHAT_SAC folders the GUI imports or reads (hardware backends, simulator, hardware/plant JSON)
CHAT_SAC_DIRS = ["cartpole_rl", "configs"]
SETTINGS = Path("settings") / "rig_settings.json"
MACHINE_KEYS = ("hardware_config", "backend", "theta_sign")
SKIP_DIRS = {"__pycache__", ".pytest_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo"}
CODE_SUFFIXES = {".py"}


def chat_sac_root() -> Path:
    bundled = ROOT / "CHAT_SAC"
    return bundled if (bundled / "cartpole_rl").is_dir() else (ROOT.parent / "CHAT_SAC")


def _wanted(p: Path) -> bool:
    return not (SKIP_DIRS & set(p.parts) or p.suffix in SKIP_SUFFIXES or p.name.startswith("~$"))


def _tree(src: Path) -> list[Path]:
    return sorted(f.relative_to(src) for f in src.rglob("*") if f.is_file() and _wanted(f.relative_to(src)))


def plan(dest: Path) -> list[tuple[Path, Path]]:
    """(source, destination) pairs for all files except the settings."""
    pairs = [(ROOT / f, dest / f) for f in FILES]
    for d in DIRS:
        pairs += [(ROOT / d / f, dest / d / f) for f in _tree(ROOT / d)]
    cs = chat_sac_root()
    for d in CHAT_SAC_DIRS:
        pairs += [(cs / d / f, dest / "CHAT_SAC" / d / f) for f in _tree(cs / d)]
    return pairs


def merged_settings(dest_file: Path) -> tuple[str, dict]:
    src = json.loads((ROOT / SETTINGS).read_text(encoding="utf-8"))
    kept = {}
    if dest_file.is_file():
        old = json.loads(dest_file.read_text(encoding="utf-8"))
        kept = {k: old[k] for k in MACHINE_KEYS if k in old}
        src.update(kept)
    return json.dumps(src, indent=2), kept


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dest", nargs="?", type=Path, default=DEFAULT_DEST,
                    help="destination folder of the self-contained copy")
    ap.add_argument("--dry-run", action="store_true", help="list the changes without copying")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    dest = args.dest.expanduser().resolve()
    if dest == ROOT:
        print("The destination is this folder itself")
        return 1
    cs = chat_sac_root()
    if not (cs / "cartpole_rl" / "hardware").is_dir():
        print(f"CHAT_SAC not found at {cs}")
        return 1
    print(f"From {ROOT}\n     {cs}\nTo   {dest}" + ("   (dry run)" if args.dry_run else ""))

    new = changed = same = 0
    kept_newer: list[Path] = []
    for src, dst in plan(dest):
        if dst.is_file() and filecmp.cmp(src, dst, shallow=False):
            same += 1
            continue
        newer = dst.is_file() and dst.stat().st_mtime > src.stat().st_mtime + 2
        if newer and src.suffix not in CODE_SUFFIXES:
            kept_newer.append(dst)            # edited in the destination (e.g. a document): never overwrite
            print(f"  kept    {dst.relative_to(dest)}  (newer in the destination; copy by hand if wanted)")
            continue
        # Code is always replaced: a sync tool (OneDrive) can make an old copy look newer, and mixing old
        # CHAT_SAC code with new igor_ident code breaks the GUI.
        tag = "changed" if dst.exists() else "new"
        new, changed = new + (tag == "new"), changed + (tag == "changed")
        note = "  (code newer in the destination: overwritten anyway)" if newer else ""
        print(f"  {tag:7s} {dst.relative_to(dest)}{note}")
        if not args.dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    sfile = dest / SETTINGS
    text, kept = merged_settings(sfile)
    if not (sfile.is_file() and sfile.read_text(encoding="utf-8") == text):
        print(f"  {'changed' if sfile.exists() else 'new':7s} {SETTINGS}")
        if not args.dry_run:
            sfile.parent.mkdir(parents=True, exist_ok=True)
            sfile.write_text(text, encoding="utf-8")
    if kept:
        print("  settings: kept the destination's " + ", ".join(f"{k}={v!r}" for k, v in kept.items()))
    else:
        print("  settings: no previous rig_settings.json, copied as is "
              f"(backend={json.loads(text).get('backend')!r}); set the backend, theta_sign and "
              "hardware configuration in the GUI on the rig PC")

    # files left in the destination that no longer exist here (not deleted)
    expected = {d for _, d in plan(dest)}
    roots = [dest / d for d in DIRS] + [dest / "CHAT_SAC" / d for d in CHAT_SAC_DIRS]
    stale = [f for r in roots if r.is_dir() for f in r.rglob("*")
             if f.is_file() and _wanted(f.relative_to(r)) and f not in expected]
    for f in stale:
        print(f"  stale   {f.relative_to(dest)}  (not in the source; delete by hand if unwanted)")
    print(f"{new} new, {changed} changed, {same} unchanged" + (f", {len(stale)} stale" if stale else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
