"""Run the experiment protocol against the simulated rig, inline and faster than real time.

The emulated operator stops the pole, sets the initial angle and releases it, so the complete
acquisition path (homing, pendulum zero, guidance states, release/end detection, saving) is
exercised and the recordings can be fed to ``analyze.py lab``:

  python rehearse.py                       # whole protocol, data/runs/<stamp>_sim_rehearsal
  python rehearse.py --only FD_P20 MS_A1_P12 --repeats 1
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from crane_ident.experiments import Runner, load_protocol  # noqa: E402
from crane_ident.rig import SyncRig  # noqa: E402
from crane_ident.settings import RUNS_DIR, Calibration, load_settings  # noqa: E402


def run(args) -> Path:
    settings = load_settings()
    settings["backend"] = "sim"
    cal = Calibration(Path(args.calibration) if args.calibration else None)
    rig = SyncRig(settings, cal.get("sim"))
    rig.send({"op": "connect"})
    protocol = load_protocol(args.protocol)
    if args.repeats:
        for spec in protocol["experiments"]:
            spec["repeats"] = args.repeats
    session = Path(args.session) if args.session else RUNS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_sim_rehearsal"
    runner = Runner(rig, settings, protocol, backend="sim", calibration=cal, session_dir=session, sim_operator=True,
                    log=print if args.verbose else (lambda m: print(m) if m.startswith(("Saved", "FAULT", "Rail",
                                                                                      "Pendulum", "Campaign")) else None))

    def until(cond, max_s):
        ticks = int(max_s / rig.core.dt)
        for _ in range(0, ticks, 5):
            rig.advance(5)
            runner.update(*rig.poll())
            if cond():
                return True
        print(f"timeout in state {runner.state}: {runner.instruction}")
        return False

    t0 = time.perf_counter()
    if args.full_rail or "rail" not in cal.get("sim"):
        runner.procedure("rail_full")
    else:
        runner.procedure("rail_left")
    until(lambda: runner._proc is None, 300)
    runner.procedure("pole_zero")
    until(lambda: runner._proc is None, 60)
    items = runner.items()
    if args.only:
        items = [it for it in items if it[0]["id"] in args.only]
    runner.start(items)
    until(lambda: runner.current is None and runner.state in ("idle", "paused"), 24 * 3600)
    print(f"{len(runner.saved)} records in {session} ({time.perf_counter() - t0:.1f} s wall, "
          f"{runner._t() / 60:.1f} min rig time)")
    rig.close()
    return session


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", help="protocol YAML (default protocols/default_protocol.yaml)")
    ap.add_argument("--only", nargs="+", help="run only these experiment ids, e.g. FD_P20 MS_A1_P12")
    ap.add_argument("--repeats", type=int, help="repetitions of every experiment (default: as in the protocol)")
    ap.add_argument("--session", help="session folder (default data/runs/<stamp>_sim_rehearsal)")
    ap.add_argument("--calibration", help="calibration JSON (default data/rig_calibration.json)")
    ap.add_argument("--full-rail", action="store_true", help="calibrate the whole rail, not only the left end")
    ap.add_argument("--verbose", action="store_true", help="print every log line")
    return ap


def main(argv=None):
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
