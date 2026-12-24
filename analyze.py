"""Identification and reporting for the PI-TS unknown-damping study.

  python analyze.py synthetic                 # manuscript benchmark (Section V-VI), checks the code
  python analyze.py friction --runs data/runs/<session> [...]
  python analyze.py lab --runs data/runs/<session> [...]     # friction + swing identification + paper section
  python analyze.py lab --runs data/runs --backend pokeys --pdf
  python analyze.py joint --runs data/runs/<session> [...]   # cart + swing equations together (joint.py)
  python analyze.py lab --runs data/runs/<s1> data/runs/<s2> --group per-folder   # one analysis per session

Outputs go next to the recordings: every run writes a new folder <data folder>/results/<name>_<YYYYMMDD_HHMMSS>/
(the current time), where the data folder is the --runs folder (one session) or the common parent of several --runs
folders; --out overrides, --reuse rebuilds the newest earlier run of <name>. Each run folder has run_settings.json:
the command, every option, the derivative filters, the recordings, the code version and the outcome. Several folders are
analysed together (one model from all their recordings) unless --group per-folder is given: then every folder
that holds recordings (also those found below a --runs folder such as data/runs) gets its own analysis in
<folder>/results/<name> (with --out: <out>/<folder name>). Names: lab for rig
recordings, lab_sim for simulated ones, lab_mixed for a mix, friction, joint. The synthetic benchmark has no
recordings and writes to results/synthetic_<time>.
lab/synthetic: results.json, predictions.npz, figures (PDF+PNG), LaTeX tables and paper/experimental_section.tex
(+ a compiled preview and the manuscript with the section appended when --pdf is given and LaTeX is installed),
report/model_report.tex: identification and evaluation of every model plus plots of every experiment, and
report/pendulum_identification.tex: a copy of docs/pendulum_identification.tex (+ docs/shared/) that reads its
numbers and tables (report/method_values.tex + method_tab_*.tex) from the same folder.
joint: joint_results.json, joint_predictions.npz, figures/, SUMMARY.md and report/system_identification.tex: a
copy of docs/system_identification.tex (+ docs/shared/) with its values (report/system_values.tex +
system_tab_*.tex). --pdf compiles the documents; --no-report skips the report folder.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from crane_ident import plots  # noqa: E402
from crane_ident.identify import INERTIA_MODES, L_FINETUNE, IdentConfig, identify  # noqa: E402

MANUSCRIPT = ROOT / "docs" / "PI_TS_unknown_damping_manuscript.pdf"
PENDULUM_DOC = ROOT / "docs" / "pendulum_identification.tex"
SYSTEM_DOC = ROOT / "docs" / "system_identification.tex"
SHARED_DIR = ROOT / "docs" / "shared"         # sections both documents \input


def _log(msg):
    print(msg, flush=True)


def save_results(res: dict, records, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    preds = res.pop("_predictions")
    omegas = res.pop("_omegas")
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    arrays = {}
    for name, lst in preds.items():
        for r, y in zip(records, lst):
            arrays[f"{name}|{r.name}"] = y
    for name, lst in omegas.items():            # predicted angular speed of every model (Results tab)
        for r, om in zip(records, lst):
            arrays[f"{name}~omega|{r.name}"] = om
    for r in records:
        arrays[f"measured|{r.name}"] = r.y
        arrays[f"acc|{r.name}"] = r.a
        for key, val in (("pos", r.s), ("posref", r.s_ref), ("accref", r.a_ref), ("omega", r.omega_f),
                         ("alpha", r.alpha_f), ("vel", r.v), ("volts", r.u)):
            if val is not None:
                arrays[f"{key}|{r.name}"] = val
    np.savez_compressed(out / "predictions.npz", **arrays)
    from crane_ident.model_store import export_swing
    files = export_swing(res, out)          # models/<name>.json: every model, loadable on its own (Transfer tab)
    _log(f"{len(files)} model files in {out / 'models'}")
    return preds, omegas


def make_figures(res, records, preds, fig_dir: Path) -> list[str]:
    files = []
    sel = res.get("selection", {}).get("K")
    id_peak = None
    try:
        from crane_ident.report import _peak_omega
        id_peak = max(_peak_omega(r) for r in records if r.split == "id")
    except ValueError:
        pass
    files += plots.fig_rmse_vs_K(res, fig_dir)
    files += plots.fig_damping_laws(res, fig_dir, id_peak)
    if sel:
        files += plots.fig_memberships(res, sel, fig_dir)
        files += plots.fig_sensitivity(res, sel, fig_dir)
        files += plots.fig_residuals(res, records, preds, fig_dir, f"tsnf_learned_K{sel}")
    files += plots.fig_predictions(res, records, preds, fig_dir, "test")
    files += plots.fig_predictions(res, records, preds, fig_dir, "val", name="fig_val_predictions")
    files += plots.fig_record_rmse(res, fig_dir, "test")
    files += plots.fig_data_overview(records, fig_dir)
    return files


def compile_pdf(paper_dir: Path, title: str):
    latexmk = shutil.which("latexmk")
    if not latexmk:
        _log("latexmk not found: skipping the PDF build")
        return
    standalone = paper_dir / "experimental_section_preview.tex"
    standalone.write_text(rf"""\documentclass[journal]{{IEEEtran}}
\usepackage{{amsmath,amssymb,graphicx,booktabs}}
\begin{{document}}
\title{{{title}}}
\author{{Generated preview of the added section}}
\maketitle
\setcounter{{section}}{{6}}
\input{{experimental_section}}
\end{{document}}
""", encoding="utf-8")
    subprocess.run([latexmk, "-pdf", "-interaction=nonstopmode", "-quiet", standalone.name], cwd=paper_dir,
                   check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pdf = standalone.with_suffix(".pdf")
    if not pdf.is_file():
        _log(f"PDF build failed; see {standalone.with_suffix('.log')}")
        return
    _log(f"Section preview: {pdf}")
    kpse = shutil.which("kpsewhich")
    has_pdfpages = kpse and subprocess.run([kpse, "pdfpages.sty"], capture_output=True, text=True).stdout.strip()
    if MANUSCRIPT.is_file() and has_pdfpages:
        shutil.copy(MANUSCRIPT, paper_dir / "manuscript_original.pdf")
        merged = paper_dir / "manuscript_with_experiments.tex"
        merged.write_text(r"""\documentclass{article}
\usepackage{pdfpages}
\begin{document}
\includepdf[pages=-]{manuscript_original.pdf}
\includepdf[pages=-]{experimental_section_preview.pdf}
\end{document}
""", encoding="utf-8")
        subprocess.run([latexmk, "-pdf", "-interaction=nonstopmode", "-quiet", merged.name], cwd=paper_dir,
                       check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if merged.with_suffix(".pdf").is_file():
            _log(f"Manuscript with the new section appended: {merged.with_suffix('.pdf')}")
    subprocess.run([latexmk, "-c"], cwd=paper_dir, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _copy_kept(src: Path, dst: Path, transform=None) -> bool:
    """Copy ``src`` to ``dst`` unless ``dst`` was edited there (newer than the source); True if written."""
    if dst.is_file() and dst.stat().st_mtime > src.stat().st_mtime + 2:
        _log(f"Kept {dst} (edited there; newer than {src})")
        return False
    text = src.read_text(encoding="utf-8")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(transform(text) if transform else text, encoding="utf-8")
    return True


def copy_doc(src: Path, report_dir: Path, shared: Path = SHARED_DIR) -> Path | None:
    r"""Copy a hand-edited document of docs/ and the shared sections (docs/shared/*.tex -> report_dir/shared/)
    into ``report_dir``, with ``\resultsdir`` pointing to that folder, so the document sits next to its numbers.
    A file edited in the report folder (newer than its source in docs/) is kept."""
    if not src.is_file():
        return None

    def point_here(text: str) -> str:
        return "".join(r"\newcommand{\resultsdir}{.}   % set by analyze.py: the numbers are in this folder" + "\n"
                       if ln.lstrip().startswith(r"\newcommand{\resultsdir}") else ln
                       for ln in text.splitlines(keepends=True))
    dst = report_dir / src.name
    _copy_kept(src, dst, point_here)
    if shared.is_dir():
        for f in sorted(shared.glob("*.tex")):
            _copy_kept(f, report_dir / "shared" / f.name)
    return dst


def make_report(res, records, preds, out: Path, args, *, runs=None, friction=None, figures_dir=None,
                simulated=False, prep=None):
    if args.no_report:
        return
    from crane_ident.method_report import write_method_values
    from crane_ident.model_report import compile_report, write_model_report
    # numbers and tables for the hand-edited docs/pendulum_identification.tex, plus a copy of it next to them
    write_method_values(res, records, out / "report", prep=prep, simulated=simulated, log=_log)
    method = copy_doc(PENDULUM_DOC, out / "report")
    _log("Model report (identification and evaluation of every model, plots of every experiment)")
    tex = write_model_report(res, records, preds, out / "report", runs=runs, friction=friction,
                             figures_dir=figures_dir, simulated=simulated, log=_log)
    if args.pdf:
        compile_report(tex, log=_log)
        if method is not None:
            compile_report(method, log=_log)


# ------------------------------------------------------------------------------------------------
# Run folders and their settings: every run writes to a new <data folder>/results/<name>_<YYYYMMDD_HHMMSS>
# ------------------------------------------------------------------------------------------------
STAMP: str | None = None            # time stamp of this invocation (shared by the folders of --group per-folder)
ARGV: list[str] = []                # the command line of this invocation
_OPEN_RUNS: list[tuple[Path, dict]] = []
SETTINGS_FILE_NAME = "run_settings.json"


def output_dir(args, name: str, *, marker: str = "results.json", base: Path | None = None) -> Path | None:
    """--out if given; with --reuse the newest earlier run of ``name``; else a new time-stamped run folder."""
    from crane_ident.dataset import latest_run, run_dir, run_stamp
    if args.out:
        return Path(args.out)
    if getattr(args, "reuse", False):
        if base is not None:
            runs = sorted(p for p in base.glob(f"{name}_*") if (p / marker).is_file())
            return runs[-1] if runs else None
        return latest_run(args.runs, name, marker)
    stamp = STAMP or run_stamp()
    if base is not None:
        out = base / f"{name}_{stamp}"
        k = 2
        while out.exists():
            out, k = base / f"{name}_{stamp}_{k}", k + 1
        return out
    return run_dir(args.runs, name, stamp)


def _jsonable(v):
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v if isinstance(v, (str, int, float, bool)) or v is None else str(v)


def code_version() -> dict:
    """git commit of this folder (and whether it has uncommitted changes), if it is a git checkout."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              timeout=5)
        if head.returncode != 0:
            return {"git": None}
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=ROOT, capture_output=True, text=True,
                               timeout=10)
        return {"git": head.stdout.strip(), "uncommitted_changes": bool(dirty.stdout.strip())}
    except (OSError, subprocess.SubprocessError):
        return {"git": None}


def start_run(out: Path, args, **extra) -> dict:
    """Write ``run_settings.json`` into the new run folder: command, options, filters, data, code version."""
    import datetime as _dt
    import platform
    import scipy
    out.mkdir(parents=True, exist_ok=True)
    info = {"created": _dt.datetime.now().isoformat(timespec="seconds"), "status": "running", "folder": str(out),
            "command": "python analyze.py " + subprocess.list2cmdline(ARGV),
            "analysis": args.cmd, "options": _jsonable(vars(args)),
            "data": [str(p) for p in getattr(args, "runs", []) or []],
            "code": code_version(),
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
            **_jsonable(extra)}
    info["_t0"] = __import__("time").perf_counter()
    _write_settings(out, info)
    _OPEN_RUNS.append((out, info))
    return info


def finish_run(out: Path, info: dict, status: str = "ok", **extra) -> None:
    import datetime as _dt
    import time as _time
    info.update(status=status, finished=_dt.datetime.now().isoformat(timespec="seconds"),
                seconds=round(_time.perf_counter() - info.get("_t0", _time.perf_counter()), 1), **_jsonable(extra))
    _write_settings(out, info)
    _OPEN_RUNS[:] = [(o, i) for o, i in _OPEN_RUNS if i is not info]


def _write_settings(out: Path, info: dict) -> None:
    (out / SETTINGS_FILE_NAME).write_text(json.dumps({k: v for k, v in info.items() if not k.startswith("_")},
                                                     indent=1), encoding="utf-8")


def _close_open_runs(status: str) -> None:
    for out, info in list(_OPEN_RUNS):
        finish_run(out, info, status=status)


def filter_settings(filt: dict) -> dict:
    from crane_ident.filters import describe_set, set_to_spec
    return {"filters": filt, "filter_text": set_to_spec(filt), "filter_description": describe_set(filt)}


def cmd_synthetic(args):
    from crane_ident.report import write_section
    from crane_ident.synthetic import L_BENCH, make_records
    out = output_dir(args, "synthetic", base=ROOT / "results")
    if out is None:
        _log("--reuse: no earlier synthetic run")
        return 1
    run = start_run(out, args)
    records = make_records(args.seed)
    cfg = IdentConfig(omega_max=2.0, l=L_BENCH, synthetic=True, K_list=tuple(args.K), workers=args.workers,
                      nn_hidden=tuple(args.H), nn_layers=nn_layers(args), **nn_training(args), **ts_settings(args), **lam_settings(args),
                      **rollout_settings(args), **l_finetune_settings(args), jacobian=args.jacobian)
    res = identify(records, cfg, log=_log)
    preds, _ = save_results(res, records, out)
    make_figures(res, records, preds, out / "figures")
    _log(f"Results in {out}")
    from crane_ident.report import summary_markdown
    (out / "SUMMARY.md").write_text(summary_markdown(res, False), encoding="utf-8")
    print((out / "SUMMARY.md").read_text())
    make_report(res, records, preds, out, args, figures_dir=out / "figures")
    finish_run(out, run, identification_config=cfg.to_dict())
    return 0


def cmd_friction(args):
    from crane_ident.friction import analyse
    out = output_dir(args, "friction", marker="friction_results.json")
    run = start_run(out, args)
    res = analyse(args.runs, out, log=_log)
    _log(json.dumps(res.get("feedforward", {}), indent=1)[:2000])
    _log(f"Friction results in {out}")
    finish_run(out, run)
    return 0


def cmd_lab(args):
    from crane_ident.dataset import PrepConfig, analysis_dir, estimate_l_eff, find_runs, load_records
    from crane_ident.friction import analyse
    from crane_ident.report import write_section
    runs = find_runs(args.runs)
    if args.backend:
        runs = [f for f in runs if json.loads(f.read_text(encoding="utf-8")).get("backend") == args.backend]
    if not runs:
        _log("No recordings found")
        return 1
    metas = [json.loads(f.read_text(encoding="utf-8")) for f in runs]
    backends = sorted({str(m.get("backend")) for m in metas})
    simulated = all(m.get("backend") == "sim" for m in metas)
    # simulated (or mixed) recordings never overwrite the laboratory results
    default_out = "lab" if backends == ["pokeys"] else ("lab_sim" if simulated else "lab_mixed")
    out = output_dir(args, default_out)
    if out is None:
        _log(f"--reuse: no earlier {default_out} run of these recordings (give its folder with --out)")
        return 1
    paper = out / "paper"
    fig_dir = paper / "figures"
    _log(f"{len(runs)} recordings, backend(s): {', '.join(backends)} -> {out}")
    from crane_ident.filters import describe_set, load_settings, normalize_set, parse_spec
    filt = parse_spec(args.filter) if args.filter else load_settings(args.filter_file)
    if args.decimate is not None:                   # overrides the decimation of the filter settings
        filt = normalize_set({**filt, "decimate": args.decimate})
    _log(f"Derivative filters: {describe_set(filt)}")
    run = start_run(out, args, recordings=[str(f) for f in runs], **filter_settings(filt))
    rail_len = next((m["calibration"]["rail"]["length"] for m in metas if m.get("calibration", {}).get("rail")), None)
    friction = analyse(runs, fig_dir, log=_log) if any(m["spec"].get("split") == "friction" for m in metas) else {}
    prep = PrepConfig(max_seconds=args.max_seconds, filter=filt, theta_sign=args.theta_sign)
    signs: dict = {}
    records = load_records(runs, prep, log=_log, signs=signs)
    if args.backend:
        records = [r for r in records if r.meta.get("backend") == args.backend]
    _log(f"{len(records)} swing records: " + ", ".join(f"{s}={sum(r.split == s for r in records)}"
                                                      for s in ("id", "val", "test")))
    l_eff, l_source, lcal = starting_length(args, [r.meta for r in records], lambda: estimate_l_eff(records, log=_log))
    if not l_eff:
        return 1
    K = tuple(args.K)
    cfg = IdentConfig(K_list=K, l=float(l_eff), workers=args.workers, omega_max=args.omega,
                      nn_hidden=tuple(args.H), nn_layers=nn_layers(args), **nn_training(args), **ts_settings(args), filter=filt, **lam_settings(args),
                      **rollout_settings(args), **l_finetune_settings(args), **inertia_settings(args),
                      jacobian=args.jacobian)
    if args.quick:
        cfg.max_iter_fixed, cfg.max_iter_joint, cfg.max_iter_baseline = 25, 30, 20
        cfg.l_finetune_iter = min(cfg.l_finetune_iter, 20)
        cfg.inertia_iter = min(cfg.inertia_iter, 20)
    if args.reuse and (out / "results.json").is_file() and (out / "predictions.npz").is_file():
        res = json.loads((out / "results.json").read_text(encoding="utf-8"))
        stored = np.load(out / "predictions.npz")
        names = {(r["name"], r["n"]) for r in res["records"]}
        if names != {(r.name, r.n) for r in records}:           # n differs too when the decimation changed
            _log("--reuse: the stored results were computed from different records; rerun without --reuse")
            return 1
        negated = lambda chk: sorted(k for k, v in chk.items() if v.get("applied", 1.0) < 0)  # noqa: E731
        if negated(signs) != negated(res.get("theta_sign", {})):
            _log("--reuse: the stored results used another angle sign; rerun without --reuse")
            return 1
        preds = {m: [stored[f"{m}|{r.name}"] for r in records] for m in res["models"]}
        _log(f"Reusing the identification in {out / 'results.json'}")
    else:
        res = identify(records, cfg, log=_log)
        res["calibration"] = {"l_eff": l_eff, "l_eff_fits": lcal.get("fits", []), "rail_length": rail_len,
                              "simulated": simulated, "l_source": l_source, "l_detect": not args.no_l_detect}
        res["theta_sign"] = signs
        preds, _ = save_results(res, records, out)
    make_figures(res, records, preds, fig_dir)
    write_section(res, records, paper, friction=friction, calib={"l_eff": l_eff, "rail_length": rail_len},
                  simulated=simulated, fig_dir="figures")
    print((paper / "SUMMARY.md").read_text())
    if args.pdf:
        compile_pdf(paper, "Experimental Validation on a Laboratory Gantry Crane")
    make_report(res, records, preds, out, args, runs=runs, friction=friction, figures_dir=fig_dir,
                simulated=simulated, prep=prep)
    finish_run(out, run, identification_config=res.get("config", cfg.to_dict()), preparation=asdict(prep),
               reused=bool(args.reuse))
    _log(f"Results in {out}")
    return 0


def cmd_joint(args):
    from crane_ident.dataset import PrepConfig, analysis_dir, estimate_l_eff, find_runs, load_records
    from crane_ident.joint import JointConfig, JointPrep, identify_joint, load_joint_records, save_joint
    runs = find_runs(args.runs)
    if args.backend:
        runs = [f for f in runs if json.loads(f.read_text(encoding="utf-8")).get("backend") == args.backend]
    if not runs:
        _log("No recordings found")
        return 1
    out = output_dir(args, "joint", marker="joint_results.json")
    simulated = all(json.loads(f.read_text(encoding="utf-8")).get("backend") == "sim" for f in runs)
    from crane_ident.filters import decimation, describe_set, load_settings, parse_spec
    filt = parse_spec(args.filter) if args.filter else load_settings(args.filter_file)
    if decimation(filt) > 1:
        _log(f"Joint model: the decimation by {decimation(filt)} of the filter settings is not used "
             "(the servo replica runs at the 100 Hz controller tick)")
        filt = {k: v for k, v in filt.items() if k != "decimate"}
    _log(f"Derivative filters: {describe_set(filt)}")
    run = start_run(out, args, recordings=[str(f) for f in runs], **filter_settings(filt))
    from crane_ident.dataset import recording_parameters
    params = [recording_parameters(json.loads(f.read_text(encoding="utf-8"))) for f in runs]
    l_eff, l_source, lcal = starting_length(
        args, params, lambda: estimate_l_eff(load_records(runs, PrepConfig(filter=filt), log=_log), log=_log))
    if not l_eff:
        return 1
    prep = JointPrep(max_seconds=args.max_seconds, window_s=args.window,
                     include_breakaway=args.include_breakaway, filter=filt)
    _log(f"{len(runs)} recordings -> {out}")
    records, sessions = load_joint_records(runs, prep, l=float(l_eff), theta_sign=args.theta_sign,
                                           backend=args.backend, log=_log)
    if not records:
        _log("No usable records")
        return 1
    cfg = JointConfig(K_list=tuple(args.K), H_list=() if args.nn == "none" else tuple(args.H), l=float(l_eff),
                      workers=args.workers,
                      delay=args.delay, harmonics=args.harmonics, every=args.every)
    if args.quick:
        cfg.max_iter, cfg.max_iter_eq, cfg.nn_starts = 8, 30, 1
    elif args.max_iter:
        cfg.max_iter = args.max_iter
    res = identify_joint(records, cfg, n_sessions=len(sessions), log=_log)
    res["sessions"] = sessions
    res["prep"] = asdict(prep)
    res["calibration"] = {"l_eff": float(l_eff), "l_eff_fits": lcal.get("fits", []) if lcal else [],
                          "max_deg": 6.0, "given": bool(args.l), "l_source": l_source,
                          "l_detect": not args.no_l_detect}
    res["simulated"] = simulated
    save_joint(res, records, out, log=_log)
    print((out / "SUMMARY.md").read_text(encoding="utf-8"))
    if not args.no_report:
        from crane_ident.method_report import write_system_values
        from crane_ident.model_report import compile_report
        res.pop("_predictions", None)
        write_system_values(res, out / "report", simulated=simulated, log=_log)
        doc = copy_doc(SYSTEM_DOC, out / "report")
        if args.pdf and doc is not None:
            compile_report(doc, log=_log)
    finish_run(out, run, identification_config=asdict(cfg), preparation=asdict(prep))
    _log(f"Results in {out}")
    return 0


def recording_folders(args) -> list[Path]:
    """The folders that directly hold the recordings selected by --runs (and --backend)."""
    from crane_ident.dataset import find_runs
    files = find_runs(args.runs)
    if getattr(args, "backend", None):
        files = [f for f in files if json.loads(f.read_text(encoding="utf-8")).get("backend") == args.backend]
    return sorted({f.parent for f in files})


def per_folder(cmd, args) -> int:
    """Run ``cmd`` once for every recording folder (--group per-folder); returns 1 if any run failed."""
    import copy
    import traceback
    folders = recording_folders(args)
    if not folders:
        _log("No recordings found")
        return 1
    _log(f"One analysis per data folder ({len(folders)}): " + ", ".join(f.name for f in folders))
    done: list[tuple[Path, int]] = []
    for i, folder in enumerate(folders, 1):
        a = copy.copy(args)
        a.runs = [str(folder)]
        a.out = Path(args.out) / folder.name if args.out else None
        _log("")
        _log(f"=== [{i}/{len(folders)}] {folder} ===")
        try:
            code = cmd(a) or 0
        except Exception as error:      # noqa: BLE001 - keep going with the other folders
            traceback.print_exc()
            _close_open_runs(f"failed: {type(error).__name__}: {error}")
            code = 1
        _close_open_runs(f"failed (exit code {code})" if code else "ok")
        done.append((folder, code))
    _log("")
    _log("=== Summary ===")
    for folder, code in done:
        _log(f"  {'ok    ' if code == 0 else 'FAILED'} {folder.name}")
    return int(any(code for _, code in done))


NN_CHOICES = ("2-layer", "1-layer", "none")
DECIMATE_CHOICES = (1, 2, 3, 4, 5)


def nn_layers(args) -> int:
    """Hidden layers of the neural damping law from --nn (0: no neural model); --nn-layers of older commands."""
    if getattr(args, "nn_layers", None):
        return int(args.nn_layers)
    return {"2-layer": 2, "1-layer": 1, "none": 0}[args.nn]


def nn_training(args) -> dict:
    """IdentConfig fields of the network training from --nn-optimizer, --nn-epochs, --nn-batch, --nn-lr."""
    return {"nn_optimizer": args.nn_optimizer, "nn_epochs": args.nn_epochs, "nn_batch": args.nn_batch,
            "nn_lr": args.nn_lr, "nn_patience": args.nn_patience}


def lam_settings(args) -> dict:
    """IdentConfig fields of the regulariser weight from --lam, --lam-scale and --lam-grid."""
    return {"lam": float(getattr(args, "lam", 1e-4)),
            "lam_relative": getattr(args, "lam_scale", "absolute") == "relative",
            "lam_grid": tuple(getattr(args, "lam_grid", None) or ())}


def starting_length(args, params: list[dict], detect) -> tuple[float | None, str, dict]:
    """The equivalent pendulum length the identification starts from: (l [m] or None, where it came from, the
    free-decay calibration). ``--l`` when given; else the free decays (``detect()``, ``dataset.estimate_l_eff``)
    unless ``--no-l-detect``; else (or when no small free decay is found) the pendulum length set for the sessions
    in the Data tab, then their cable length (``params``: ``dataset.recording_parameters`` of the recordings)."""
    if args.l:
        _log(f"Equivalent pendulum length l = {args.l:.4f} m (given, --l)")
        return float(args.l), "given (--l)", {}
    lcal, why = {}, "length detection off (--no-l-detect)"
    if not args.no_l_detect:
        lcal = detect() or {}
        if lcal.get("l_eff"):
            src = f"{len(lcal['fits'])} free decays, std {lcal['l_eff_std']:.4f} m"
            _log(f"Equivalent pendulum length l = {lcal['l_eff']:.4f} m (from {src})")
            return float(lcal["l_eff"]), src, lcal
        why = "no small-amplitude ID free decay"
    for key, what in (("pendulum_length_m", "pendulum length set for the sessions"),
                      ("cable_length_m", "cable length (pivot to load)")):
        vals = [float(p[key]) for p in params if p.get(key)]
        if vals:
            l = float(np.median(vals))
            src = f"{what}, {len(vals)} of {len(params)} recordings"
            _log(f"Equivalent pendulum length l = {l:.4f} m ({why}: {src})"
                 + ("; the equivalent length of a load with size differs from the cable: set l in the Data tab "
                    "(Set session parameters) or pass --l" if key == "cable_length_m" else ""))
            return l, src, lcal
    _log(f"No equivalent pendulum length: {why}, and none set for the sessions (Data tab, Set session "
         "parameters) nor a cable length recorded. Pass --l" + ("" if args.no_l_detect else
                                                                 " or record small free decays (under 6 degrees)"))
    return None, "", lcal


def ts_settings(args) -> dict:
    """IdentConfig fields of the PI-TS laws from --membership, --consequent, --ts-stop, --ts-stop-tol,
    --ts-stop-patience and --ts-max-iter."""
    out = {"ts_membership": getattr(args, "membership", "triangular"),
           "ts_consequent": getattr(args, "consequent", "linear"),
           "ts_stop": getattr(args, "ts_stop", "objective"),
           "ts_stop_tol": float(getattr(args, "ts_stop_tol", 1e-6)),
           "ts_stop_patience": int(getattr(args, "ts_stop_patience", 3))}
    if out["ts_stop_tol"] <= 0 or out["ts_stop_patience"] < 1:
        raise SystemExit("--ts-stop-tol must be positive and --ts-stop-patience at least 1")
    n = getattr(args, "ts_max_iter", None)
    if n:
        out["max_iter_fixed"] = out["max_iter_joint"] = int(n)
    return out


def inertia_settings(args) -> dict:
    """IdentConfig fields of the inertia function from --inertia, --inertia-span and --inertia-iter."""
    span = float(getattr(args, "inertia_span", 0.5))
    if not 0.0 < span <= 1.0:
        raise SystemExit("--inertia-span must be in (0, 1]")
    return {"inertia": getattr(args, "inertia", "none"), "inertia_span": span,
            "inertia_iter": int(getattr(args, "inertia_iter", 60))}


def l_finetune_settings(args) -> dict:
    """IdentConfig fields of the length fine-tune from --l-finetune, --l-span and --l-iter."""
    span = float(getattr(args, "l_span", 0.5))
    if not 0.0 < span <= 1.0:
        raise SystemExit("--l-span must be in (0, 1]")
    return {"l_finetune": getattr(args, "l_finetune", "none"), "l_finetune_span": span,
            "l_finetune_iter": int(getattr(args, "l_iter", 60))}


def rollout_settings(args) -> dict:
    """IdentConfig fields of the rollout windows from --horizon and --overlap."""
    horizon = getattr(args, "horizon", None)
    overlap = float(getattr(args, "overlap", 0.0) or 0.0)
    if horizon is not None and horizon <= 0:
        raise SystemExit("--horizon must be positive (leave it out for the free run)")
    if not 0.0 <= overlap <= 0.9:
        raise SystemExit("--overlap must be between 0 and 0.9")
    return {"horizon_s": float(horizon) if horizon else None, "overlap": overlap}


L_DETECT_HELP = ("do not detect the starting pendulum length from the small free decays: use --l, else the "
                 "pendulum length set for the sessions in the Data tab, else their cable length (the same fallback "
                 "is used when no small free decay is found)")
GROUP_HELP = ("together: one analysis (one model) from the recordings of all --runs folders, written to their "
              "common parent; per-folder: a separate analysis for every folder that holds recordings, each in "
              "<folder>/results/<name>")


def build_parser() -> argparse.ArgumentParser:
    """The command line of every analysis (also used by igor_gui.py to build its forms)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    helps = {"synthetic": "manuscript benchmark (no recordings): checks the identification code",
             "friction": "friction maps of the cart and the suggested servo feed-forward",
             "lab": "swing only (phi): damping models driven by the measured cart acceleration, paper section"}
    runs_help = "session folders or recording files (several allowed); outputs go next to them"
    for name in ("synthetic", "friction", "lab"):
        p = sub.add_parser(name, help=helps[name], description=helps[name])
        if name != "synthetic":
            p.add_argument("--runs", nargs="+", default=[str(ROOT / "data" / "runs")], help=runs_help)
            p.add_argument("--backend", choices=("sim", "pokeys"),
                           help="use only rig (pokeys) or only simulated (sim) recordings (default: all)")
            p.add_argument("--group", choices=("together", "per-folder"), default="together", help=GROUP_HELP)
        p.add_argument("--out", type=Path, help="output folder (default: a new <data folder>/results/<name>_<YYYYMMDD_HHMMSS>)")
        p.add_argument("--workers", type=int, default=0, help="parallel processes (0 = one per CPU core)")
        p.add_argument("--K", type=int, nargs="+", default=[2, 3, 5, 7, 9], help="PI-TS rule counts to try")
        if name != "friction":
            p.add_argument("--membership", choices=("triangular", "gaussian", "gaussian-learned"),
                           default="triangular",
                           help="membership functions of the PI-TS models: triangular (eqs. (10)-(12)); gaussian = "
                                "normalised Gaussians whose widths come from the input range (neighbouring "
                                "memberships of the uniform grid cross at 1/2) and stay fixed; gaussian-learned = "
                                "normalised Gaussians whose widths are fitted too (K more parameters)")
            p.add_argument("--consequent", choices=("linear", "constant"), default="linear",
                           help="rule consequents of the PI-TS models: linear = first-order TS, every rule has a "
                                "local line eta_j + s_j (|w| - xi_j) through its knot (K more parameters, slopes "
                                "bounded so the damping stays within its bounds); constant = zero-order TS, every "
                                "rule has one damping value eta_j (the manuscript, eq. (12))")
            p.add_argument("--ts-stop", choices=("objective", "step", "gradient", "iterations"),
                           default="objective",
                           help="when a PI-TS fit stops before its iteration limit: objective = the relative "
                                "decrease of J per iteration is below --ts-stop-tol; step = the largest parameter "
                                "change is below it; gradient = the scaled gradient is below it; each "
                                "--ts-stop-patience iterations in a row; iterations = always run to the limit")
            p.add_argument("--ts-stop-tol", type=float, default=1e-6,
                           help="tolerance of --ts-stop (objective: e.g. 1e-6 relative decrease; step: e.g. 1e-4; "
                                "gradient: e.g. 1e-3)")
            p.add_argument("--ts-stop-patience", type=int, default=3,
                           help="iterations in a row the --ts-stop test must hold")
            p.add_argument("--ts-max-iter", type=int, default=0,
                           help="iteration limit of every PI-TS fit (0 = 100 fixed-knot / 140 learned-knot)")
            p.add_argument("--H", type=int, nargs="+", default=[2, 3, 5],
                           help="neural damping law: units per hidden layer to try")
            p.add_argument("--nn", choices=NN_CHOICES, default="2-layer",
                           help="neural damping law: tanh network with 2 hidden layers (H^2+4H+1 parameters), "
                                "1 hidden layer (3H+1), or none (no neural model)")
            p.add_argument("--nn-layers", type=int, choices=(1, 2), default=None, help=argparse.SUPPRESS)
            p.add_argument("--nn-optimizer", choices=("lm", "adam"), default="lm",
                           help="training of the neural damping law: lm = Levenberg-Marquardt (Gauss-Newton) on all "
                                "windows, as the other models; adam = backpropagation through the simulation and "
                                "Adam on shuffled mini-batches of windows, cosine learning-rate decay, the epoch of "
                                "the lowest validation loss kept (the deep-learning training loop)")
            p.add_argument("--nn-epochs", type=int, default=150, help="adam: passes over the training windows")
            p.add_argument("--nn-batch", type=int, default=32,
                           help="adam: windows (or records) per mini-batch, 0 = all (full-batch Adam)")
            p.add_argument("--nn-lr", type=float, default=3e-2,
                           help="adam: initial learning rate (cosine decay to 1 %% of it)")
            p.add_argument("--nn-patience", type=int, default=0,
                           help="adam: stop after this many epochs without a lower validation loss (0 = all epochs)")
            p.add_argument("--horizon", type=float, default=None,
                           help="rollout windows [s]: fit and validate on windows of this length, each simulated "
                                "from the filtered angle and rate at its start, instead of one free run per record "
                                "(e.g. 3 = about two swing periods); the evaluation reports free run and windows "
                                "(default: free run only)")
            p.add_argument("--overlap", type=float, default=0.0,
                           help="overlap of the rollout windows as a fraction of --horizon, 0 to 0.9 (0.5: a new "
                                "window every half horizon)")
            p.add_argument("--jacobian", choices=("ad", "fd"), default="ad",
                           help="Jacobian of the Gauss-Newton (Levenberg-Marquardt) steps: ad = exact, by automatic "
                                "differentiation through the RK4 simulation; fd = central differences")
            p.add_argument("--lam", type=float, default=1e-4, help="regulariser weight lambda of the damping laws")
            p.add_argument("--lam-scale", choices=("relative", "absolute"),
                           default="relative" if name == "lab" else "absolute",
                           help="relative: the weight is lambda x the objective of the constant-damping fit, so it "
                                "keeps its effect whatever the model error; absolute: lambda as is (manuscript)")
            p.add_argument("--lam-grid", type=float, nargs="+", default=None,
                           help="lambda values to try for every PI-TS and network fit, kept per model by the "
                                "validation RMSE, e.g. 1e-5 1e-4 1e-3 1e-2 (one extra fit per value and model; "
                                "default: only --lam)")
            p.add_argument("--l-finetune", choices=L_FINETUNE, default="none",
                           help="after the identification, refit the pendulum length l together with the damping "
                                "law, starting from the fitted law and the l calibrated from the free decays: "
                                "selected = the selected PI-TS and network, all = every fitted model; each gives a "
                                "new model <name>_lfit (default none: l stays as calibrated)")
            p.add_argument("--l-span", type=float, default=0.5,
                           help="length fine-tune: l may change by this fraction at most, l/(1+span) ... l(1+span)")
            p.add_argument("--l-iter", type=int, default=60, help="length fine-tune: Gauss-Newton iterations per model")
        if name == "synthetic":
            p.add_argument("--seed", type=int, default=0, help="noise realisation of the benchmark")
        if name == "lab":
            p.add_argument("--l", type=float, help="equivalent pendulum length [m] (default: from small free decays)")
            p.add_argument("--no-l-detect", action="store_true", help=L_DETECT_HELP)
            p.add_argument("--inertia", choices=INERTIA_MODES, default="none",
                           help="after the identification, refit models with the cable length L and the load mass "
                                "m of every record as measured (Data tab: Set session parameters) and the inertia "
                                "J = k m L^2 + n, k and n fitted with the damping law, so each record gets its own "
                                "l_eq = J/(m L): selected = parametric, selected PI-TS and network, all = every "
                                "fitted model; each gives a new model <name>_J. Two or more different (L, m) in the "
                                "id records are needed to fit n; with one, n = 0 (default none)")
            p.add_argument("--inertia-span", type=float, default=0.5,
                           help="inertia function: k may change by this fraction at most from l/L, k/(1+span) ... "
                                "k(1+span)")
            p.add_argument("--inertia-iter", type=int, default=60,
                           help="inertia function: Gauss-Newton iterations per model")
            p.add_argument("--omega", type=float, help="Omega [rad/s] (default: 1.1 x peak ID speed)")
            p.add_argument("--max-seconds", type=float, default=60.0, help="seconds after the release used per record")
            p.add_argument("--theta-sign", choices=("auto", "keep"), default="auto",
                           help="auto: negate the angle of a session recorded with the wrong rig theta_sign (the "
                                "swing then answers the cart acceleration in the wrong direction; checked per "
                                "session folder by regressing the swing acceleration on the cart's); keep: as recorded")
            p.add_argument("--decimate", type=int, choices=DECIMATE_CHOICES, default=None,
                           help="decimate the 100 Hz grid before the filters (anti-alias low-pass, every k-th "
                                "sample): 1 = none, 2 = 50 Hz, 3 = 33.3 Hz, 4 = 25 Hz, 5 = 20 Hz; the filter windows "
                                "then span k times longer, so the derivatives are less noisy, and the fits run about "
                                "k times faster (default: as in the filter settings, Filter tab)")
            p.add_argument("--filter-file", type=Path, default=None,
                           help="derivative filter (JSON from the Filter tab; default settings/filter_settings.json, "
                                "else Savitzky-Golay 21/3)")
            p.add_argument("--filter", default=None,
                           help="derivative filters as text, copied from the Filter tab, e.g. "
                                "'phi=savgol(window=21,order=3) x=kalman(cutoff_hz=3)'; overrides --filter-file")
            p.add_argument("--quick", action="store_true", help="reduced iteration limits (smoke tests)")
            p.add_argument("--reuse", action="store_true",
                           help="rebuild figures, friction and text from the saved results of --out, or of the newest earlier run")
        if name != "friction":
            p.add_argument("--pdf", action="store_true", help="compile the LaTeX outputs (needs latexmk)")
            p.add_argument("--no-report", action="store_true",
                           help="skip report/model_report.tex (per-model report with plots of every experiment)")
    joint_help = "cart + swing (x + phi): both equations together, closed loop with the servo replica"
    p = sub.add_parser("joint", help=joint_help, description=joint_help)
    p.add_argument("--runs", nargs="+", default=[str(ROOT / "data" / "runs")], help=runs_help)
    p.add_argument("--backend", choices=("sim", "pokeys"),
                   help="use only rig (pokeys) or only simulated (sim) recordings (default: all)")
    p.add_argument("--group", choices=("together", "per-folder"), default="together", help=GROUP_HELP)
    p.add_argument("--out", type=Path, help="output folder (default: a new <data folder>/results/joint_<YYYYMMDD_HHMMSS>)")
    p.add_argument("--workers", type=int, default=0, help="parallel processes (0 = one per CPU core)")
    p.add_argument("--K", type=int, nargs="+", default=[2, 3, 5], help="PI-TS rules (both equations)")
    p.add_argument("--H", type=int, nargs="+", default=[2, 3, 5], help="hidden units of the networks")
    p.add_argument("--nn", choices=("1-layer", "none"), default="1-layer",
                   help="neural friction and damping laws (one hidden layer), or none (no neural family)")
    p.add_argument("--l", type=float, help="equivalent pendulum length [m] (default: from small free decays)")
    p.add_argument("--no-l-detect", action="store_true", help=L_DETECT_HELP)
    p.add_argument("--max-seconds", type=float, default=30.0, help="swing records: seconds after the release")
    p.add_argument("--filter-file", type=Path, default=None,
                   help="derivative filter (JSON from the Filter tab; default settings/filter_settings.json, "
                        "else Savitzky-Golay 21/3)")
    p.add_argument("--filter", default=None,
                   help="derivative filters as text, copied from the Filter tab, e.g. "
                        "'phi=savgol(window=21,order=3) x=kalman(cutoff_hz=3)'; overrides --filter-file")
    p.add_argument("--window", type=float, default=20.0, help="friction experiments: window length [s]")
    p.add_argument("--every", type=int, default=5, help="compare the outputs every n-th sample")
    p.add_argument("--harmonics", type=int, default=1, help="rail ripple harmonics in the friction (0 = none)")
    p.add_argument("--delay", type=int, help="actuator delay [samples] (default: from the equation error)")
    p.add_argument("--theta-sign", choices=("auto", "keep"), default="auto",
                   help="auto: negate the angle of a session recorded with the wrong theta_sign")
    p.add_argument("--include-breakaway", action="store_true", help="also fit the FR_BREAK voltage ramps")
    p.add_argument("--max-iter", type=int, help="iteration limit of the joint fits (default 60)")
    p.add_argument("--quick", action="store_true", help="reduced iteration limits (smoke tests)")
    p.add_argument("--pdf", action="store_true", help="compile report/system_identification.tex (needs latexmk)")
    p.add_argument("--no-report", action="store_true",
                   help="skip report/ (system_identification.tex and its values)")
    return ap


def main(argv=None):
    global STAMP, ARGV
    from crane_ident.dataset import run_stamp
    ARGV = list(sys.argv[1:] if argv is None else argv)
    STAMP = run_stamp()
    args = build_parser().parse_args(argv)
    cmd = {"synthetic": cmd_synthetic, "friction": cmd_friction, "lab": cmd_lab, "joint": cmd_joint}[args.cmd]
    if getattr(args, "group", "together") == "per-folder":
        return per_folder(cmd, args)
    try:
        code = cmd(args) or 0
    except BaseException as error:
        _close_open_runs(f"failed: {type(error).__name__}: {error}")
        raise
    _close_open_runs(f"failed (exit code {code})" if code else "ok")
    return code


if __name__ == "__main__":
    sys.exit(main())
