"""Copy everything the crane GUI needs into one self-contained folder (e.g. for the lab PC).

  python deploy_gui.py                       # default destination below
  python deploy_gui.py D:\\lab\\igor_ident     # any other folder
  python deploy_gui.py --dry-run             # only list what would change

The destination gets the igor_ident code plus the two CHAT_SAC folders the GUI imports
(``cartpole_rl`` and ``configs``) under ``<dest>/CHAT_SAC``; ``crane_ident/hw.py`` uses that bundled
copy when it exists, so no separate CHAT_SAC folder is needed next to the destination.

Safe to rerun:
* code (``.py``) is always brought up to date, so igor_ident and the bundled CHAT_SAC/cartpole_rl are
  never a mix of versions;
* configuration that already exists in the destination is never changed: the hardware configs in
  ``CHAT_SAC/configs`` and ``settings/rig_settings.json`` are copied only when missing there. Parts a
  kept file lacks are filled with defaults at run time and listed as warnings in the GUI, so they can be
  added by hand;
* other files: only new or changed ones are written, and one newer in the destination (edited there) is
  kept; nothing in the destination is deleted (files that no longer exist here are listed);
* ``data/``, ``results/`` and ``paper/`` (recordings, calibration, outputs) are never touched.

The script copies itself too, so it can be run again from the copy (e.g. OneDrive -> lab PC).
"""
from __future__ import annotations

import argparse
import filecmp
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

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
SKIP_DIRS = {"__pycache__", ".pytest_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo"}
CODE_SUFFIXES = {".py"}
STAMP = "DEPLOYED.json"        # what was deployed from where; shown by the GUI at start


def _newest_code(root: Path) -> float:
    return max((f.stat().st_mtime for f in (root / "cartpole_rl").rglob("*.py")), default=0.0)


def chat_sac_candidates() -> list[Path]:
    """CHAT_SAC copies this script could deploy from: the development checkout next to igor_ident and a
    bundled copy inside it (when run from a deployed copy)."""
    return [p for p in (ROOT.parent / "CHAT_SAC", ROOT / "CHAT_SAC") if (p / "cartpole_rl" / "hardware").is_dir()]


def chat_sac_root() -> Path:
    """The most recently updated CHAT_SAC (newest cartpole_rl code), never a stale bundled copy."""
    found = chat_sac_candidates()
    return max(found, key=_newest_code) if found else ROOT.parent / "CHAT_SAC"


def _git_commit(path: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(path), "log", "-1", "--format=%h %cs"], capture_output=True,
                             text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--", "."], capture_output=True,
                           text=True, timeout=10).stdout.strip()
    return out.stdout.strip() + (" + uncommitted changes" if dirty else "")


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


def _is_config(rel: Path) -> bool:
    """Machine-specific configuration (destination-relative path): hardware/plant configs and the settings."""
    return rel.parts[:2] == ("CHAT_SAC", "configs") or rel == SETTINGS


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
    for other in chat_sac_candidates():
        if other != cs:
            print(f"     (not {other}: its cartpole_rl code is older)")
    commits = {"igor_ident": _git_commit(ROOT), "CHAT_SAC": _git_commit(cs)}
    try:        # deploying from a deployed copy (no git): carry its stamp over
        previous = json.loads((ROOT / STAMP).read_text(encoding="utf-8"))
        commits["igor_ident"] = commits["igor_ident"] or previous.get("igor_ident_commit")
        commits["CHAT_SAC"] = commits["CHAT_SAC"] or previous.get("chat_sac_commit")
    except (OSError, ValueError):
        pass
    for name, commit in commits.items():
        if commit:
            print(f"     {name} at {commit}")

    new = changed = same = 0
    kept_newer: list[Path] = []
    kept_config: list[Path] = []
    for src, dst in plan(dest):
        if dst.is_file() and filecmp.cmp(src, dst, shallow=False):
            same += 1
            continue
        if dst.is_file() and _is_config(dst.relative_to(dest)):
            kept_config.append(dst)           # machine-specific: never changed by a deploy (listed below)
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
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            except OSError as error:
                print(f"  FAILED  {dst.relative_to(dest)}: {error}")

    sfile = dest / SETTINGS
    if sfile.is_file():
        print(f"  kept    {SETTINGS}  (existing settings, not changed)")
    else:
        text = (ROOT / SETTINGS).read_text(encoding="utf-8")
        print(f"  new     {SETTINGS}  (backend={json.loads(text).get('backend')!r}; set the backend, theta_sign "
              "and hardware configuration in the GUI on the rig PC)")
        if not args.dry_run:
            sfile.parent.mkdir(parents=True, exist_ok=True)
            sfile.write_text(text, encoding="utf-8")
    if kept_config:
        print(f"  kept    {len(kept_config)} existing configuration file(s) that differ from the source, not changed: "
              + ", ".join(sorted(p.name for p in kept_config)))
    if kept_config or sfile.is_file():
        print("  Kept configuration is used as it is: anything it lacks takes the default and is listed as a "
              "WARNING in the GUI (log and Hardware tab), so you can add it by hand.")

    # files left in the destination that no longer exist here (not deleted)
    expected = {d for _, d in plan(dest)}
    roots = [dest / d for d in DIRS] + [dest / "CHAT_SAC" / d for d in CHAT_SAC_DIRS]
    stale = [f for r in roots if r.is_dir() for f in r.rglob("*")
             if f.is_file() and _wanted(f.relative_to(r)) and f not in expected]
    for f in stale:
        print(f"  stale   {f.relative_to(dest)}  (not in the source; delete by hand if unwanted)")
    print(f"{new} new, {changed} changed, {same} unchanged" + (f", {len(stale)} stale" if stale else ""))
    if args.dry_run:
        return 0

    # The code in the destination must now be exactly the source's (igor_ident and CHAT_SAC/cartpole_rl).
    differ = [d for s, d in plan(dest) if s.suffix in CODE_SUFFIXES
              and not (d.is_file() and filecmp.cmp(s, d, shallow=False))]
    for d in differ:
        print(f"  NOT UPDATED {d.relative_to(dest)}")
    stamp = {"deployed": time.strftime("%Y-%m-%d %H:%M:%S"), "igor_ident_source": str(ROOT),
             "chat_sac_source": str(cs), "igor_ident_commit": commits["igor_ident"],
             "chat_sac_commit": commits["CHAT_SAC"]}
    (dest / STAMP).write_text(json.dumps(stamp, indent=2), encoding="utf-8")
    if differ:
        print(f"ERROR: {len(differ)} code file(s) could not be updated (open in another program?). Close the GUI "
              "and run the deploy again.")
        return 1
    print(f"Code verified: igor_ident and CHAT_SAC/cartpole_rl in the destination match the source ({STAMP}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
