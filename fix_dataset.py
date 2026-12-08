r"""Cleaned copies of recording sessions (crane_ident/fix.py): zero of the angle per experiment, first pass
after a hand release removed. Writes <session>_fix next to every session; the originals are not changed.

  python fix_dataset.py                                  # every rig session in data\runs
  python fix_dataset.py --runs data\runs\20261201_081707_pokeys --overwrite
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[str(ROOT / "data" / "runs")],
                    help="session folders, or folders of sessions (each gets a <session>_fix copy)")
    ap.add_argument("--backend", choices=("pokeys", "sim", "all"), default="pokeys",
                    help="fix only sessions recorded with this backend (sim data have no lost pulses)")
    ap.add_argument("--tol", type=float, default=0.05,
                    help="largest accepted difference [deg] between the starting angle and the swing's own zero "
                         "(twice this against the swing-equation offset)")
    ap.add_argument("--out", type=Path, help="destination folder (one session only; default <session>_fix)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing <session>_fix (its analyses are kept)")
    ap.add_argument("--no-figures", action="store_true", help="skip the figures of results/fix/")
    return ap


def main(argv=None) -> int:
    from crane_ident.fix import fix_session, sessions_to_fix
    args = build_parser().parse_args(argv)
    sessions = sessions_to_fix(args.runs, None if args.backend == "all" else args.backend)
    if not sessions:
        print("No sessions found")
        return 1
    if args.out and len(sessions) > 1:
        print("--out needs exactly one session")
        return 1
    for s in sessions:
        print(f"Session {s.name}", flush=True)
        try:
            summary = fix_session(s, args.out, tol_deg=args.tol, figures=not args.no_figures,
                                  overwrite=args.overwrite, log=lambda m: print(m, flush=True))
        except FileExistsError as error:
            print(f"  skipped: {error}")
            continue
        print(f"Results in {summary['destination']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
