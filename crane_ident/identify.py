"""Identification of every candidate model on a set of records, with the paper's protocol.

Models (names used in results, tables and figures):

======================  =====================================================================
``oracle_exact``        exact eight-rule PI-TS with the hidden law (synthetic data only)
``oracle_local``        small-angle model with the oracle slope d0 (synthetic data only)
``local_logdec``        small-angle model, d0 from the logarithmic decrement of small free decays
``local_fitted``        small-angle model with one output-error-fitted constant d
``nonlinear_const``     exact gravity / coupling, one fitted constant d
``parametric``          exact gravity / coupling, fitted bv w + bq |w| w + bc tanh(w/eps)
``tsnf_fixed_K{K}``     PI-TS neuro-fuzzy, uniform fixed knots, fitted eta (at most 100 iterations)
``tsnf_learned_K{K}``   PI-TS neuro-fuzzy, knots and eta fitted from 3 partitions (at most 140 iterations)
``nn_H{H}``             same physics, rho_d(|w|) from a tanh network with ``nn_layers`` hidden layers of H
                        units (two layers: H^2 + 4H + 1 parameters; one layer: 3H + 1), best of
                        ``nn_starts`` random starts (140 iterations)
======================  =====================================================================

PI-TS rule consequents (``ts_consequent``): ``linear`` (default, first-order TS: rule j has the local line
eta_j + s_j (|w| - xi_j), K more parameters, ``model.TriangularLaw``) or ``constant`` (zero-order, the manuscript:
rule j has eta_j). The learned-knot fits start from the fixed-knot fit's values and slopes.

PI-TS stopping (``ts_stop``, ``ts_stop_tol``, ``ts_stop_patience``; ``model.fit_lm``): the TS fits converge in far
fewer iterations than their limits, so they stop when the relative decrease of J (``objective``), the largest
parameter step (``step``) or the scaled gradient (``gradient``) stays below ``ts_stop_tol`` for
``ts_stop_patience`` iterations in a row; ``iterations`` runs every fit to its limit (``max_iter_fixed``,
``max_iter_joint``). The rule applies to every fit of a PI-TS law (also its lam sweep, length fine-tune and
inertia refits); the other models keep J's relative decrease below 1e-10 twice. Each fit records its
``stop_reason``.

Regulariser weight: ``lam`` (absolute, as in the manuscript) or, with ``lam_relative``, ``lam`` times the
objective J_c of the constant-damping fit, so that the weight of the regulariser does not depend on how many
sigma the model error is. With ``lam_grid`` every PI-TS and network fit is repeated for each lam of the grid
and the lam with the lowest mean validation RMSE is kept per model (``fit.lambda_sweep`` in the results).

Rollout windows (``horizon_s``): instead of one free run per record, every record is cut into windows of
``horizon_s`` seconds (starting every ``horizon_s * (1 - overlap)`` s, so they overlap when ``overlap`` > 0), each
simulated from the filtered angle and rate at its first sample; the windows of a record share its weight. All
fits use the windows, the selection of lam, K and H uses the windowed validation RMSE (``val_win``), and the
evaluation reports the free-run (``id``, ``val``, ``test``) and windowed (``id_win``, ``val_win``, ``test_win``)
RMSE.

Selection (Section IV-C): smallest K whose mean validation RMSE of the learned-knot model is at
most ``selection_tolerance`` times the lowest one. The network size H is selected by the same rule
(``nn_selection``), so the two learned damping models are compared at their validated sizes.

Length fine-tune (``l_finetune``, optional, after the selection): the length ``l`` calibrated from the small free
decays is kept for the fits above. With ``l_finetune`` = ``selected`` (the selected PI-TS and network) or ``all``
(every fitted model) each of those models is refitted with ``l`` as one more parameter, together with its damping
parameters, from the fitted law and the calibrated ``l`` (``model.LengthFitLaw``: ``l`` within ``l / (1 + span)``
... ``l (1 + span)``, ``l_finetune_iter`` iterations, the model's own regulariser weight). The result is a new
model ``<name>_lfit`` (``LFIT_SUFFIX``) with the damping law refitted and the plant at the fitted length, evaluated
like the others; ``results['l_finetune']`` lists the lengths. The selection is not changed by it.

Inertia function (``inertia``, optional, after the selection and the length fine-tune): the swing equation divided
by the moment of inertia, ``theta'' = -(m g L / J) sin(theta) - (m a L / J) cos(theta) - d``, with the cable length
``L`` and the load mass ``m`` of every record taken as measured (the session parameters of the Data tab) and the
inertia from the linear function ``J = k m L^2 + n`` (``model.InertiaLaw``, ``Plant.inertia_k``): ``k`` (1 for a
point mass) and ``n`` [kg m^2] (hook, sensor, cable: inertia that does not scale with the load) are fitted together
with the damping law, so every record gets its own equivalent length ``l_eq = J / (m L)``. With ``inertia`` =
``selected`` (the parametric law, the selected PI-TS and network) or ``all`` each of those models is refitted from
its fit with ``k = l / L`` and ``n = 0`` (``k`` within a factor ``1 + inertia_span``, ``inertia_iter``
iterations). The id records need at least two different (L, m) to separate ``k`` from ``n``; with one, ``n`` stays
0 and only ``k`` is fitted. Records without a cable length keep the calibrated ``l``; records without a mass use
the median mass of the others (1 kg when none has one: ``n`` is then per kg of load). The result is a model
``<name>_J`` (``INERTIA_SUFFIX``) whose plant carries ``inertia_k``, ``inertia_n`` and ``mass``;
``results['inertia']`` lists them with the equivalent length of every measured (L, m).
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, field
import math
import multiprocessing as mp
import os
import queue
import time
from typing import Any, Sequence

import numpy as np

from .dataset import free_decay_part, release_angle, start_amplitude
from .model import (DEG, Batch, ConstantLaw, GaussianLaw, InertiaLaw, Law, LengthFitLaw, NeuralLaw, Objective, OracleLaw,
                    ParametricLaw, Plant, Record, TriangularLaw, fit_lm, predict, record_geometry, rmse_deg,
                    sensitivity_indicator, window_records,
                    window_rmse_deg)


@dataclass
class IdentConfig:
    K_list: tuple[int, ...] = (2, 3, 5, 7, 9)
    omega_max: float | None = None          # Omega; None = from identification records (see auto_omega)
    omega_margin: float = 1.10
    dmin: float = 0.001
    dmax: float = 2.0
    delta: float = 0.005
    # memberships of the PI-TS laws: "triangular" (eqs. (10)-(12)), "gaussian" (normalised Gaussians, widths from
    # the input range and kept), "gaussian-learned" (normalised Gaussians, widths fitted with eta and the knots)
    ts_membership: str = "triangular"
    # rule consequents of the PI-TS laws: "linear" (first-order TS: rule j has the local line eta_j + s_j (z - xi_j),
    # K more parameters) or "constant" (zero-order TS: rule j has eta_j, eq. (12))
    ts_consequent: str = "linear"
    # stopping of the PI-TS fits (model.fit_lm), besides the iteration limits: "objective" (relative decrease of J
    # below ts_stop_tol), "step" (largest parameter change below ts_stop_tol), "gradient" (scaled gradient below
    # ts_stop_tol), each ts_stop_patience accepted iterations in a row; "iterations": only the iteration limits
    ts_stop: str = "objective"
    ts_stop_tol: float = 1e-6
    ts_stop_patience: int = 3
    lam: float = 1e-4
    # True: the regulariser weight is lam * J_c, J_c the objective of the constant-damping fit (stage 1), so
    # lam keeps its meaning whatever the residual level (sigma normalises to the sensor noise, but lab model
    # errors are tens of sigma and an absolute lam then has no effect). False: lam is absolute (manuscript (22)).
    lam_relative: bool = False
    # lam values tried for every regularised law (PI-TS, network); the one with the lowest mean validation
    # RMSE is kept per model, as K and H are chosen. Empty: only lam.
    lam_grid: tuple[float, ...] = ()
    sigma: float = 0.002
    # Rollout windows: None = output error over whole records (free run). A horizon [s] fits on windows of that
    # length (every record cut into pieces starting every horizon * (1 - overlap) s, each started from the
    # filtered angle and rate at its first sample), and selects lam, K and H on the validation windows; the
    # evaluation reports both the free-run and the windowed RMSE.
    horizon_s: float | None = None
    overlap: float = 0.0
    # Jacobian of the Gauss-Newton steps: "ad" exact, by forward-mode automatic differentiation through the RK4
    # simulation (crane_ident/autodiff.py); "fd" central differences (2n simulations per iteration)
    jacobian: str = "ad"
    substeps: int = 2
    max_iter_fixed: int = 100
    max_iter_joint: int = 140
    max_iter_baseline: int = 60
    powers: tuple[float, ...] = (1.0, 2.0, 3.0)
    nn_hidden: tuple[int, ...] = (2, 3, 5)  # units per hidden layer of the neural damping law
    nn_layers: int = 2                      # hidden layers (2: 13, 22, 46 parameters; 1: 7, 10, 16; 0: no network)
    nn_starts: int = 3                      # random starts per size (as the three partitions of PI-TS)
    # training of the networks: "lm" (Levenberg-Marquardt, as the other models) or "adam" (backpropagation through
    # the simulation, Adam on mini-batches of nn_batch windows, nn_epochs epochs, cosine decay from nn_lr, the
    # parameters of the lowest validation loss kept; backprop.py)
    nn_optimizer: str = "lm"
    nn_epochs: int = 150
    nn_batch: int = 32
    nn_lr: float = 3e-2
    nn_patience: int = 0
    selection_tolerance: float = 1.01
    l: float = 0.8
    workers: int = 0                        # 0 = min(cpu, jobs)
    synthetic: bool = False                 # adds the oracle models
    oracle_d0: float = 0.850
    logdec_max_deg: float = 6.0             # free decays up to this |theta0| feed local_logdec
    seed: int = 0
    progress_seconds: float = 20.0          # a running fit reports its iteration this often (0 = never)
    filter: dict | None = None              # derivative filters {"theta", "s"} (filters.py); None: Savitzky-Golay 21/3
    # length fine-tune after the identification: "none", "selected" (selected PI-TS and network) or "all" (every
    # fitted model): l fitted together with the damping parameters, l within l / (1 + span) ... l (1 + span)
    l_finetune: str = "none"
    l_finetune_span: float = 0.5
    l_finetune_iter: int = 60
    # inertia function after the identification: "none", "selected" (parametric, selected PI-TS and network) or
    # "all": J = k m L^2 + n fitted with the damping law, L and m measured per record, k within k0 / (1 + span) ...
    inertia: str = "none"
    inertia_span: float = 0.5
    inertia_iter: int = 60

    def to_dict(self):
        return asdict(self)


# ----------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------
def auto_omega(records: Sequence[Record], margin=1.10, filter_cfg: dict | None = None) -> float:
    """Omega from the peak |omega| of the identification records (filtered angle derivative)."""
    from .filters import derivatives, pick
    f_theta = pick(filter_cfg, "theta")
    peak = 0.0
    for r in records:
        if r.split != "id" or len(r.y) < 7:
            continue
        om = derivatives(r.y, r.dt, f_theta)[1]
        peak = max(peak, float(np.max(np.abs(om))))
    return float(math.ceil(margin * max(peak, 0.2) * 10.0) / 10.0)


def fit_damped_sine(record: Record, max_seconds: float = 15.0) -> dict[str, float]:
    """theta(t) = A exp(-s t) cos(wd t + phi) + c on the first seconds of a free decay."""
    from scipy.optimize import least_squares
    n = min(record.n, int(max_seconds / record.dt))
    t, y = record.t[:n], record.y[:n]
    # initial frequency from zero crossings
    yc = y - np.mean(y)
    zc = np.flatnonzero(np.diff(np.signbit(yc)))
    wd0 = math.pi / np.mean(np.diff(t[zc])) if len(zc) > 3 else 4.0
    if record.omega0 != 0.0:        # starts in motion: amplitude and phase from (theta0, omega0)
        A0 = math.hypot(record.theta0, record.omega0 / wd0)
        ph0 = math.atan2(-record.omega0 / wd0, record.theta0)
    else:
        A0 = record.theta0 if abs(record.theta0) > 1e-4 else float(np.max(np.abs(y)))
        ph0 = 0.0

    def res(p):
        A, s, wd, ph, c = p
        return A * np.exp(-s * t) * np.cos(wd * t + ph) + c - y

    sol = least_squares(res, [A0, 0.05, wd0, ph0, 0.0], x_scale=[abs(A0) + 1e-3, 0.05, 1.0, 1.0, 1e-3])
    A, s, wd, ph, c = sol.x
    wn = math.sqrt(wd * wd + s * s)
    amp = abs(A) * float(np.mean(np.exp(-s * t)))
    wn0 = wn * (1.0 + amp * amp / 16.0)            # first-order large-amplitude period correction
    return {"A": float(A), "sigma": float(s), "omega_d": float(wd), "phase": float(ph), "offset": float(c),
            "omega_n": float(wn), "omega_n0": float(wn0), "d0": float(2.0 * s), "l_eff": float(9.81 / wn0 ** 2),
            "mean_amplitude_deg": float(amp * DEG), "rmse_deg": float(np.sqrt(np.mean(sol.fun ** 2)) * DEG)}


LFIT_SUFFIX = "_lfit"
INERTIA_SUFFIX = "_J"
L_FINETUNE = ("none", "selected", "all")
INERTIA_MODES = L_FINETUNE


def split_lfit(name: str) -> tuple[str, bool]:
    """(the model name without ``LFIT_SUFFIX`` or ``INERTIA_SUFFIX``, whether it had one): ``tsnf_learned_K7_lfit``
    -> (``tsnf_learned_K7``, True). The base name gives the family, K or H of a refitted model; ``variant_label``
    tells the two refits apart."""
    for suffix in (LFIT_SUFFIX, INERTIA_SUFFIX):
        if name.endswith(suffix):
            return name[:-len(suffix)], True
    return name, False


def variant_label(name: str, entry: dict | None = None) -> str:
    """Label suffix of a refitted model (``split_lfit``): " + l fit (0.4513 m)", " + J(L, m)"; "" for others."""
    plant = (entry or {}).get("plant") or {}
    if name.endswith(INERTIA_SUFFIX):
        k, n = plant.get("inertia_k"), plant.get("inertia_n")
        return " + J(L, m)" + (f" (k = {k:.3f}, n = {n:.2e})" if k is not None and n is not None else "")
    if name.endswith(LFIT_SUFFIX):
        l = plant.get("l")
        return " + l fit" + (f" ({l:.4f} m)" if l else "")
    return ""


# ----------------------------------------------------------------------------------------------
# Jobs (top level so they can run in worker processes)
# ----------------------------------------------------------------------------------------------
def _make_law(spec: dict) -> Law:
    kind = spec["kind"]
    if kind == "length":
        return LengthFitLaw(_make_law(spec["inner"]), spec["l0"], spec["span"])
    if kind == "inertia":
        return InertiaLaw(_make_law(spec["inner"]), spec["k0"], spec["x_ref"], spec["span"], spec["fit_n"])
    if kind == "constant":
        return ConstantLaw(spec["dmin"], spec["dmax"])
    if kind == "parametric":
        return ParametricLaw()
    if kind == "oracle":
        return OracleLaw()
    if kind == "triangular":
        mf = spec.get("membership", "triangular")
        if mf in ("gaussian", "gaussian-learned"):
            return GaussianLaw(spec["K"], spec["Omega"], learn_knots=spec["learn"], knots=spec.get("knots"),
                               dmin=spec["dmin"], dmax=spec["dmax"], delta=spec["delta"],
                               learn_width=mf == "gaussian-learned", width=spec.get("width"),
                               consequent=spec.get("consequent", "constant"))
        if mf != "triangular":
            raise ValueError(f"unknown membership {mf!r} (triangular, gaussian, gaussian-learned)")
        return TriangularLaw(spec["K"], spec["Omega"], learn_knots=spec["learn"], knots=spec.get("knots"),
                             dmin=spec["dmin"], dmax=spec["dmax"], delta=spec["delta"],
                             consequent=spec.get("consequent", "constant"))
    if kind == "neural":
        return NeuralLaw(spec["H"], spec["Omega"], dmin=spec["dmin"], dmax=spec["dmax"],
                         layers=int(spec.get("layers", 1)))
    raise ValueError(kind)


def law_from_result(entry: dict, cfg: dict) -> Law | None:
    """Rebuild the fitted law of one ``results['models']`` entry (None for models without a law)."""
    lawd = entry.get("law", {})
    if "xi" in lawd:
        mf = "triangular"
        if lawd.get("membership") == "gaussian":
            mf = "gaussian-learned" if lawd.get("learn_width") else "gaussian"
        return _make_law({"kind": "triangular", "K": lawd["K"], "Omega": lawd["Omega"], "learn": lawd["learn_knots"],
                          "dmin": cfg["dmin"], "dmax": cfg["dmax"], "delta": cfg["delta"], "knots": lawd["xi"],
                          "membership": mf, "width": lawd.get("width0"),
                          "consequent": lawd.get("consequent", "constant")})
    if "w1" in lawd:
        return _make_law({"kind": "neural", "H": lawd["H"], "Omega": lawd["Omega"], "dmin": cfg["dmin"],
                          "dmax": cfg["dmax"], "layers": lawd.get("layers", 1)})
    if "beta_v" in lawd:
        return ParametricLaw()
    if "d" in lawd:
        return ConstantLaw(cfg["dmin"], cfg["dmax"])
    return None


# progress messages of running fits: a queue to the parent in worker processes, the log otherwise
_PROGRESS_QUEUE = None
_PROGRESS_LOG = None


def _init_worker(q):
    global _PROGRESS_QUEUE
    _PROGRESS_QUEUE = q


def _report(msg: str) -> None:
    if _PROGRESS_QUEUE is not None:
        _PROGRESS_QUEUE.put(msg)
    elif _PROGRESS_LOG is not None:
        _PROGRESS_LOG(msg)


def _is_ts(spec: dict) -> bool:
    """True for a PI-TS law spec (also inside a length or inertia wrapper)."""
    while spec.get("kind") in ("length", "inertia"):
        spec = spec["inner"]
    return spec.get("kind") == "triangular"


def _fit_job(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    law = _make_law(job["law"])
    plant = Plant(**job["plant"])
    batch = Batch(job["records"], substeps=job["substeps"])
    obj = Objective(law, batch, plant, sigma=job["sigma"], lam=job["lam"])
    every = float(job.get("progress_seconds", 0.0))
    t0 = time.perf_counter()
    last = [t0]

    def progress(it, J):
        now = time.perf_counter()
        if every > 0 and now - last[0] >= every:
            last[0] = now
            _report(f"    .. {job['label']:<24s} it {it:3d}/{job['max_iter']}  J={J:.6g}  {now - t0:.0f}s")
    extra = {}
    if job.get("optimizer") == "adam":
        from .backprop import AdamSettings, fit_adam
        st = AdamSettings(**job.get("adam", {}))

        def epoch_progress(e, n_ep, train, val):
            now = time.perf_counter()
            if every > 0 and now - last[0] >= every:
                last[0] = now
                _report(f"    .. {job['label']:<24s} epoch {e:3d}/{n_ep}  train {train:.6g}"
                        + ("" if val is None else f"  val {val:.6g}") + f"  {now - t0:.0f}s")
        res = fit_adam(law, np.asarray(job["p0"], dtype=float), job["records"], plant, sigma=job["sigma"],
                       lam=job["lam"], substeps=job["substeps"], val_records=job.get("val_records"), settings=st,
                       label=job["label"], progress=epoch_progress)
        iterations, evaluations, history = res.steps, res.steps, res.history
        extra = {"optimizer": "adam", "epochs": res.epochs, "best_epoch": res.best_epoch,
                 "val_history": res.val_history, "adam": {k: getattr(st, k) for k in st.__dataclass_fields__}}
    else:
        stop = job.get("ts_stop") if _is_ts(job["law"]) else None      # PI-TS: the configured stopping rule
        res = fit_lm(obj, np.asarray(job["p0"], dtype=float), max_iter=job["max_iter"], label=job["label"],
                     progress=progress, jacobian=job.get("jacobian", "ad"), **(stop or {}))
        iterations, evaluations, history = res.iterations, res.evaluations, res.history
        extra = {"stop_reason": res.stop_reason}
    reg = law.regularization(np.atleast_2d(res.p))
    return {"label": job["label"], "p": res.p.tolist(), "objective": res.objective, "iterations": iterations,
            "evaluations": evaluations, "seconds": res.seconds, "history": history, "law": job["law"],
            "plant": job["plant"], "group": job.get("group", job["label"]), "p0": list(job["p0"]),
            "lam": float(job.get("lam_nominal", job["lam"])), "lam_eff": float(job["lam"]),
            "reg": float(np.sum(reg ** 2)), **extra}


def _sweep_job(job: dict) -> dict:
    """Refit one regularised law for every lam of ``job['lams']`` (descending): the first fit starts from the
    model's original start, each later one from the previous (smoother) fit, so saturated bounded parameters
    of a weakly regularised fit never become the start of a strongly regularised one."""
    p, out = job["p0"], []
    for lam in job["lams"]:
        o = _fit_job({**job, "label": f"{job['label']}_lam{lam:g}", "p0": p, "lam": lam * job["lam_scale"],
                      "lam_nominal": lam})
        out.append(o)
        p = o["p"]
    return {"label": job["label"], "objective": out[-1]["objective"], "iterations": sum(o["iterations"] for o in out),
            "seconds": sum(o["seconds"] for o in out), "fits": out}


def _val_rmse(fit: dict, records: Sequence[Record], cfg: "IdentConfig") -> float:
    """Mean angle RMSE [deg] of a fit over ``records`` (the validation records): free run, or over the rollout
    windows when ``cfg.horizon_s`` is set."""
    law, p, plant = _make_law(fit["law"]), np.asarray(fit["p"]), Plant(**fit["plant"])
    if cfg.horizon_s:
        return float(np.mean(window_rmse_deg(law, p, records, plant, cfg.horizon_s, cfg.overlap, cfg.substeps,
                                             cfg.filter)))
    th = predict(law, p, records, plant, substeps=cfg.substeps)
    return float(np.mean([rmse_deg(y, r.y) for y, r in zip(th, records)]))


def nn_training_job(cfg: "IdentConfig", records: Sequence[Record], log=print) -> dict:
    """Job fields of the network fits: {} for Levenberg-Marquardt; for Adam the optimizer, its settings and the
    validation windows (or records) of the early stopping."""
    if cfg.nn_optimizer == "lm":
        return {}
    if cfg.nn_optimizer != "adam":
        raise ValueError(f"nn_optimizer must be 'lm' or 'adam', got {cfg.nn_optimizer!r}")
    val = [r for r in records if r.split == "val"]
    if val and cfg.horizon_s:
        val = window_records(val, cfg.horizon_s, cfg.overlap, cfg.filter)
    log(f"Networks: backpropagation + Adam, {cfg.nn_epochs} epochs, mini-batches of {cfg.nn_batch or 'all'}, "
        f"learning rate {cfg.nn_lr:g} (cosine decay)" + (f", the epoch of the lowest loss on {len(val)} validation "
                                                         f"{'windows' if cfg.horizon_s else 'records'} kept"
                                                         if val else ", no validation records: last epoch kept"))
    return {"optimizer": "adam", "val_records": val or None,
            "adam": {"epochs": cfg.nn_epochs, "batch_size": cfg.nn_batch, "lr": cfg.nn_lr,
                     "patience": cfg.nn_patience}}


def _fmt_time(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}h{s // 60 % 60:02d}m" if s >= 3600 else (f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s")


def _run_jobs(jobs: list[dict], workers: int, log, title: str = "", progress_seconds: float = 0.0,
              fn=None) -> list[dict]:
    """Run the fits (in parallel when workers allow) and log each one as it finishes, with the
    stage's elapsed time and a rough remaining-time estimate; long fits report their iteration."""
    global _PROGRESS_LOG
    if not jobs:
        return []
    fn = fn or _fit_job                 # a top-level job function (picklable for the worker processes)
    jobs = [{**j, "progress_seconds": progress_seconds} for j in jobs]
    n = workers or min(os.cpu_count() or 1, len(jobs))
    n = max(1, min(n, len(jobs)))
    total = len(jobs)
    log(f"{title + ': ' if title else ''}{total} fit(s) on {n} worker(s)")
    t0 = time.perf_counter()
    out: list[dict | None] = [None] * total
    done_n = 0

    def finished(i, o):
        nonlocal done_n
        out[i] = o
        done_n += 1
        el = time.perf_counter() - t0
        eta = el / done_n * (total - done_n)
        why = f" ({o['stop_reason']})" if o.get("stop_reason") and o["stop_reason"] != "max_iter" else ""
        log(f"  [{done_n:{len(str(total))}d}/{total}] {o['label']:<24s} J={o['objective']:.6g}  it={o['iterations']:3d}{why}  "
            f"{o['seconds']:.1f}s  | stage {_fmt_time(el)}" + (f", ~{_fmt_time(eta)} left" if done_n < total else ""))

    if n == 1:
        _PROGRESS_LOG = log
        try:
            for i, j in enumerate(jobs):
                finished(i, fn(j))
        finally:
            _PROGRESS_LOG = None
    else:
        q = mp.get_context("spawn").Queue()

        def drain():
            while True:
                try:
                    log(q.get_nowait())
                except queue.Empty:
                    return
        with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"), initializer=_init_worker,
                                 initargs=(q,)) as ex:
            index = {ex.submit(fn, j): i for i, j in enumerate(jobs)}
            pending = set(index)
            while pending:
                done, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
                drain()
                for f in done:
                    finished(index[f], f.result())
            drain()
    log(f"  stage done in {_fmt_time(time.perf_counter() - t0)}")
    return out


# ----------------------------------------------------------------------------------------------
# Main entry
# ----------------------------------------------------------------------------------------------
def identify(records: Sequence[Record], cfg: IdentConfig, log=print) -> dict[str, Any]:
    """Fit all models on the ``id`` records; evaluate on every split. Returns a JSON-ready dict
    plus ``_predictions`` (name -> list of arrays) for plotting."""
    t_start = time.perf_counter()
    records = list(records)
    id_recs = [r for r in records if r.split == "id"]
    if not id_recs:
        raise ValueError("No identification records")
    Omega = cfg.omega_max or auto_omega(records, cfg.omega_margin, cfg.filter)
    plant_nl = {"l": cfg.l, "linear": False}
    plant_lin = {"l": cfg.l, "linear": True}
    fit_recs = id_recs
    if cfg.horizon_s:
        if not 0.0 <= cfg.overlap < 1.0:
            raise ValueError(f"overlap must be in [0, 1), got {cfg.overlap}")
        fit_recs = window_records(id_recs, cfg.horizon_s, cfg.overlap, cfg.filter)
        log(f"Rollout windows: {cfg.horizon_s:g} s every {cfg.horizon_s * (1 - cfg.overlap):g} s "
            f"(overlap {100 * cfg.overlap:.0f} %): {len(fit_recs)} windows of {len(id_recs)} id records")
    common = {"records": fit_recs, "substeps": cfg.substeps, "sigma": cfg.sigma, "lam": cfg.lam,
              "jacobian": cfg.jacobian,
              "ts_stop": {"stop": cfg.ts_stop, "tol": cfg.ts_stop_tol, "patience": cfg.ts_stop_patience}}
    cons = {"kind": "constant", "dmin": cfg.dmin, "dmax": cfg.dmax}
    log(f"Identification: {len(id_recs)} id records, Omega = {Omega:g} rad/s, l = {cfg.l:.4f} m, K = {cfg.K_list}")
    log(f"PI-TS: {cfg.ts_membership} memberships, {cfg.ts_consequent} consequents, stop: "
        + (f"iteration limits {cfg.max_iter_fixed} / {cfg.max_iter_joint}" if cfg.ts_stop == "iterations" else
           f"{cfg.ts_stop} < {cfg.ts_stop_tol:g} x{cfg.ts_stop_patience} (limits {cfg.max_iter_fixed} / "
           f"{cfg.max_iter_joint})"))

    # Stage A: constant-damping baselines.
    c_init = ConstantLaw(cfg.dmin, cfg.dmax).init_params(0.2).tolist()
    stage_a = _run_jobs([
        {**common, "label": "local_fitted", "law": cons, "plant": plant_lin, "p0": c_init,
         "max_iter": cfg.max_iter_baseline},
        {**common, "label": "nonlinear_const", "law": cons, "plant": plant_nl, "p0": c_init,
         "max_iter": cfg.max_iter_baseline},
    ], cfg.workers, log, "Stage 1/4, constant-damping baselines", cfg.progress_seconds)
    fits = {o["label"]: o for o in stage_a}
    d_const = ConstantLaw(cfg.dmin, cfg.dmax).value(np.atleast_2d(fits["nonlinear_const"]["p"]))[0]
    # Regulariser weight: the constant law has no regulariser, so J_c is pure output error.
    J_const = float(fits["nonlinear_const"]["objective"])
    lam_scale = J_const if cfg.lam_relative else 1.0
    common["lam"], common["lam_nominal"] = cfg.lam * lam_scale, cfg.lam
    if cfg.lam_relative:
        log(f"Regulariser weight lam = {cfg.lam:g} x J_c ({J_const:.6g}) = {cfg.lam * lam_scale:.6g}")

    # Stage B: parametric physical law and the fixed uniform partitions.
    par = ParametricLaw()
    jobs_b = [{**common, "label": "parametric", "law": {"kind": "parametric"}, "plant": plant_nl,
               "p0": par.init_params(bv=max(0.5 * d_const, 1e-3), bq=max(0.1 * d_const, 1e-4),
                                     bc=max(0.05 * d_const, 1e-4), eps=0.1).tolist(),
               "max_iter": cfg.max_iter_joint}]
    for K in cfg.K_list:
        spec = {"kind": "triangular", "K": K, "Omega": Omega, "learn": False, "dmin": cfg.dmin, "dmax": cfg.dmax,
                "delta": cfg.delta, "knots": np.linspace(0, Omega, K).tolist(), "membership": cfg.ts_membership,
                "consequent": cfg.ts_consequent}
        law = _make_law(spec)
        jobs_b.append({**common, "label": f"tsnf_fixed_K{K}", "law": spec, "plant": plant_nl,
                       "p0": law.init_params(np.full(K, d_const)).tolist(), "max_iter": cfg.max_iter_fixed})
    for o in _run_jobs(jobs_b, cfg.workers, log, "Stage 2/4, parametric law and fixed TS partitions",
                       cfg.progress_seconds):
        fits[o["label"]] = o

    # Stage C: joint knot + eta fits from the three initial partitions (24).
    jobs_c = []
    for K in cfg.K_list:
        fixed = fits[f"tsnf_fixed_K{K}"]
        law_fixed = _make_law(fixed["law"])
        eta_fixed = law_fixed.eta(np.atleast_2d(fixed["p"]))[0]
        # fitted Gaussian widths of the fixed-knot fit (None: triangles, or widths from the input range)
        sig_fixed = None
        if getattr(law_fixed, "learn_width", False):
            sig_fixed = law_fixed.widths(np.atleast_2d(fixed["p"]))[0]
        s_fixed = law_fixed.slopes(np.atleast_2d(fixed["p"]))[0]       # zeros for constant consequents
        if K == 2:
            continue                                   # no interior knots: identical to the fixed fit
        for power in cfg.powers:
            knots = TriangularLaw.initial_partition(K, Omega, power, cfg.delta)
            spec = {"kind": "triangular", "K": K, "Omega": Omega, "learn": True, "dmin": cfg.dmin,
                    "dmax": cfg.dmax, "delta": cfg.delta, "membership": cfg.ts_membership,
                    "consequent": cfg.ts_consequent}
            law = _make_law(spec)
            uni = np.linspace(0, Omega, K)
            # values at the new knots from the fixed-knot law itself (with linear consequents it is not the
            # interpolant of its eta), slopes interpolated
            eta0 = (law_fixed.rho(np.atleast_2d(fixed["p"]), knots)[0] if law.linear
                    else np.interp(knots, uni, eta_fixed))
            s0 = np.interp(knots, uni, s_fixed) if law.linear else None
            if sig_fixed is None:
                p0 = law.init_params(eta0, knots, slopes=s0)
            else:                       # Gaussian widths fitted: start from those of the fixed-knot fit
                p0 = law.init_params(eta0, knots, np.interp(knots, uni, sig_fixed), slopes=s0)
            jobs_c.append({**common, "label": f"tsnf_learned_K{K}_p{power:g}", "group": f"tsnf_learned_K{K}",
                           "law": spec, "plant": plant_nl, "p0": p0.tolist(), "max_iter": cfg.max_iter_joint})
    # Neural damping law in the same slot: random starts around the constant-damping fit.
    rng = np.random.default_rng(cfg.seed)
    nn_sizes = tuple(cfg.nn_hidden) if cfg.nn_layers > 0 else ()     # nn_layers = 0: no neural model
    nn_train = nn_training_job(cfg, records, log) if nn_sizes else {}
    for H in nn_sizes:
        spec = {"kind": "neural", "H": H, "Omega": Omega, "dmin": cfg.dmin, "dmax": cfg.dmax,
                "layers": cfg.nn_layers}
        law = _make_law(spec)
        for s in range(cfg.nn_starts):
            job = {**common, "label": f"nn_H{H}_s{s + 1}", "group": f"nn_H{H}", "law": spec, "plant": plant_nl,
                   "p0": law.init_params(d_const, rng).tolist(), "max_iter": cfg.max_iter_joint}
            if nn_train:                    # Adam: its own mini-batch order per start
                job.update(nn_train, adam={**nn_train["adam"], "seed": cfg.seed + s})
            jobs_c.append(job)
    starts: dict[str, list[dict]] = {}
    for o in _run_jobs(jobs_c, cfg.workers, log, "Stage 3/4, learned TS partitions and neural nets",
                       cfg.progress_seconds):
        starts.setdefault(o["group"], []).append(o)
    for K in cfg.K_list:
        name = f"tsnf_learned_K{K}"
        if K == 2:
            fits[name] = {**fits["tsnf_fixed_K2"], "label": name, "starts": []}
            continue
        best = min(starts[name], key=lambda o: o["objective"])
        fits[name] = {**best, "label": name,
                      "starts": [{"label": o["label"], "objective": o["objective"], "iterations": o["iterations"],
                                  "stop_reason": o.get("stop_reason", "")}
                                 for o in starts[name]]}
    for H in nn_sizes:
        name = f"nn_H{H}"
        best = min(starts[name], key=lambda o: o["objective"])
        fits[name] = {**best, "label": name,
                      "starts": [{"label": o["label"], "objective": o["objective"], "iterations": o["iterations"],
                                  "stop_reason": o.get("stop_reason", "")}
                                 for o in starts[name]]}

    # Regulariser weight sweep: every regularised law refitted for the other lam values of the grid; the lam
    # with the lowest mean validation RMSE is kept per model (the test records stay unused).
    grid = sorted({float(v) for v in cfg.lam_grid if not math.isclose(float(v), cfg.lam, rel_tol=1e-9)},
                  reverse=True)
    val_recs = [r for r in records if r.split == "val"]
    if grid and not val_recs:
        log("Regulariser sweep skipped: no validation records")
    elif grid:
        names = [n for n in fits if n.startswith(("tsnf_fixed", "tsnf_learned", "nn_H")) and n != "tsnf_learned_K2"]
        jobs_s = [{**common, "label": n, "law": fits[n]["law"], "plant": fits[n]["plant"], "p0": fits[n]["p0"],
                   "max_iter": cfg.max_iter_fixed if n.startswith("tsnf_fixed") else cfg.max_iter_joint,
                   "lams": grid, "lam_scale": lam_scale, **(nn_train if n.startswith("nn_H") else {})}
                  for n in names]
        sweeps = _run_jobs(jobs_s, cfg.workers, log,
                           f"Stage 3/4, regulariser sweep lam in {{{', '.join(f'{v:g}' for v in grid)}}}",
                           cfg.progress_seconds, fn=_sweep_job)
        for name, sw in zip(names, sweeps):
            cands = [fits[name]] + sw["fits"]
            scores = [_val_rmse(c, val_recs, cfg) for c in cands]
            k = int(np.argmin(scores))
            table = sorted(({"lam": c["lam"], "lam_eff": c["lam_eff"], "objective": c["objective"], "reg": c["reg"],
                             "val_rmse_deg": s} for c, s in zip(cands, scores)), key=lambda x: x["lam"])
            fits[name] = {**cands[k], "label": name, "starts": fits[name].get("starts", []), "lambda_sweep": table}
            log(f"  {name:<24s} lam = {cands[k]['lam']:g} (validation RMSE "
                + ", ".join(f"{x['lam']:g}: {x['val_rmse_deg']:.3f}" for x in table) + " deg)")
        if "tsnf_learned_K2" in fits:
            fits["tsnf_learned_K2"] = {**fits["tsnf_fixed_K2"], "label": "tsnf_learned_K2", "starts": []}

    # Reference models without fitting.
    models: dict[str, tuple[Law, np.ndarray, Plant, int]] = {}
    if cfg.synthetic:
        models["oracle_exact"] = (OracleLaw(), np.zeros(0), Plant(l=cfg.l), 0)
        cl = ConstantLaw(cfg.dmin, cfg.dmax)
        models["oracle_local"] = (cl, cl.init_params(cfg.oracle_d0), Plant(l=cfg.l, linear=True), 0)
    logdec = []
    for r in id_recs:
        r = free_decay_part(r, cfg.logdec_max_deg)
        if r is not None:
            try:
                logdec.append({"record": r.name, **fit_damped_sine(r)})
            except Exception as error:          # noqa: BLE001 - diagnostic only
                log(f"  log-decrement fit failed on {r.name}: {error}")
    if logdec:
        d0 = float(np.median([x["d0"] for x in logdec]))
        cl = ConstantLaw(cfg.dmin, cfg.dmax)
        models["local_logdec"] = (cl, cl.init_params(min(max(d0, cfg.dmin * 1.01), cfg.dmax * 0.99)),
                                  Plant(l=cfg.l, linear=True), 0)
    for name, f in fits.items():
        if name.startswith("tsnf_learned") and "_p" in name:
            continue
        law = _make_law(f["law"])
        models[name] = (law, np.asarray(f["p"]), Plant(**f["plant"]), law.n_params)

    # Evaluation.
    results: dict[str, Any] = {"config": cfg.to_dict(), "Omega": Omega, "models": {}, "records": [],
                               "logdec": logdec,
                               "lambda": {"lam": cfg.lam, "relative": cfg.lam_relative, "J_const": J_const,
                                          "scale": lam_scale, "lam_eff": cfg.lam * lam_scale,
                                          "grid": sorted({cfg.lam, *grid}) if grid and val_recs else [cfg.lam]},
                               "rollout": ({"horizon_s": cfg.horizon_s, "overlap": cfg.overlap,
                                            "step_s": cfg.horizon_s * (1.0 - cfg.overlap), "id_windows": len(fit_recs)}
                                           if cfg.horizon_s else None)}
    for r in records:
        results["records"].append({"name": r.name, "split": r.split, "kind": r.kind, "group": r.group,
                                   # the initial state of the simulation, and the angle released from by hand
                                   # (differs when the record starts in motion, at the first zero crossing)
                                   "theta0_deg": r.theta0 * DEG, "omega0_deg_s": r.omega0 * DEG,
                                   "release_angle_deg": release_angle(r) * DEG,
                                   "start": "moving" if r.omega0 != 0.0 else "rest",
                                   "n": r.n, "duration_s": r.n * r.dt,
                                   "peak_abs_theta_deg": float(np.max(np.abs(r.y)) * DEG),
                                   "meta": r.meta})
    predictions: dict[str, list[np.ndarray]] = {}
    omegas: dict[str, list[np.ndarray]] = {}

    def evaluate(name, law, p, plant, nfit):
        th, om = predict(law, p, records, plant, substeps=cfg.substeps, return_omega=True)
        predictions[name], omegas[name] = th, om
        per = []
        for r, yhat in zip(records, th):
            row = {"name": r.name, "split": r.split, "rmse_meas_deg": rmse_deg(yhat, r.y)}
            if r.y_true is not None:
                row["rmse_true_deg"] = rmse_deg(yhat, r.y_true)
            per.append(row)
        if cfg.horizon_s:
            win = window_rmse_deg(law, p, records, plant, cfg.horizon_s, cfg.overlap, cfg.substeps, cfg.filter)
            win_true = (window_rmse_deg(law, p, records, plant, cfg.horizon_s, cfg.overlap, cfg.substeps,
                                        cfg.filter, true=True) if all(r.y_true is not None for r in records)
                        else None)
            for i, row in enumerate(per):
                row["rmse_win_deg"] = win[i]
                if win_true is not None:
                    row["rmse_win_true_deg"] = win_true[i]
        split_mean = {}
        for split in ("id", "val", "test"):
            rows = [x for x in per if x["split"] == split]
            if rows:
                vals = np.array([x["rmse_meas_deg"] for x in rows])
                split_mean[split] = _summary(vals)
                if "rmse_true_deg" in rows[0]:
                    split_mean[split + "_true"] = _summary(np.array([x["rmse_true_deg"] for x in rows]))
                if "rmse_win_deg" in rows[0]:
                    split_mean[split + "_win"] = _summary(np.array([x["rmse_win_deg"] for x in rows]))
                if "rmse_win_true_deg" in rows[0]:
                    split_mean[split + "_win_true"] = _summary(np.array([x["rmse_win_true_deg"] for x in rows]))
        entry = {"n_params": int(nfit), "per_record": per, "split": split_mean, "law": law.describe(p),
                 "p": [float(v) for v in np.ravel(p)],
                 "plant": plant.to_dict()}
        if name in fits:
            entry["fit"] = {k: fits[name][k] for k in ("objective", "iterations", "evaluations", "seconds", "lam",
                                                      "lam_eff", "reg", "stop_reason", "optimizer", "epochs", "best_epoch",
                                                      "val_history", "adam") if k in fits[name]}
            if "lambda_sweep" in fits[name]:
                entry["fit"]["lambda_sweep"] = fits[name]["lambda_sweep"]
            entry["fit"]["starts"] = fits[name].get("starts", [])
            entry["fit"]["history"] = fits[name].get("history", [])
            for key in ("l_finetune", "inertia"):
                if key in fits[name]:
                    entry[key] = fits[name][key]
        if isinstance(law, NeuralLaw):
            entry["hidden_units"] = law.H
            entry["hidden_layers"] = law.layers
        if isinstance(law, TriangularLaw):
            id_idx = [i for i, r in enumerate(records) if r.split == "id"]
            entry["sensitivity"] = sensitivity_indicator(law, p, [om[i] for i in id_idx]).tolist()
            entry["rules"] = 4 * law.K
            entry["learned_parameters"] = (2 * law.K - 2 + (law.K if getattr(law, "learn_width", False) else 0)
                                           + (law.K if law.linear else 0))
            entry["consequent"] = law.consequent
        if cfg.synthetic:
            z = np.linspace(0.0, 2.0, 401)
            rho_hat = law.rho(np.atleast_2d(p), z)[0] if law.n_params or isinstance(law, OracleLaw) else None
            if rho_hat is not None:
                entry["law_rmse"] = float(np.sqrt(np.mean((rho_hat - OracleLaw().rho_exact(z)) ** 2)))
        results["models"][name] = entry

    log(f"Stage 4/4, evaluation: {len(models)} models on {len(records)} records")
    t_eval = time.perf_counter()
    for name, (law, p, plant, nfit) in models.items():
        evaluate(name, law, p, plant, nfit)
    log(f"  evaluation done in {_fmt_time(time.perf_counter() - t_eval)}")

    # Selection rule.
    vkey = "val_win" if cfg.horizon_s else "val"            # the validation measure of the fit
    results["selection_measure"] = vkey
    learned = {K: results["models"][f"tsnf_learned_K{K}"]["split"].get(vkey, {}).get("mean")
               for K in cfg.K_list}
    if all(v is not None for v in learned.values()):
        best = min(learned.values())
        chosen = min(K for K, v in learned.items() if v <= cfg.selection_tolerance * best)
        results["selection"] = {"K": chosen, "validation": learned, "minimum": best,
                                "argmin_K": min(learned, key=learned.get), "tolerance": cfg.selection_tolerance}
        log(f"Selected K = {chosen} (validation minimum at K = {results['selection']['argmin_K']})")
    nn_val = {H: results["models"][f"nn_H{H}"]["split"].get(vkey, {}).get("mean") for H in nn_sizes}
    if nn_val and all(v is not None for v in nn_val.values()):
        best = min(nn_val.values())
        chosen = min(H for H, v in nn_val.items() if v <= cfg.selection_tolerance * best)
        results["nn_selection"] = {"H": chosen, "validation": nn_val, "minimum": best,
                                   "argmin_H": min(nn_val, key=nn_val.get), "tolerance": cfg.selection_tolerance}
        log(f"Selected network H = {chosen} (validation minimum at H = {results['nn_selection']['argmin_H']})")
    if cfg.l_finetune not in L_FINETUNE:
        raise ValueError(f"l_finetune must be one of {L_FINETUNE}, got {cfg.l_finetune!r}")
    if cfg.l_finetune != "none":
        names = [n for n in fits if not (n.startswith("tsnf_learned") and "_p" in n)]
        if cfg.l_finetune == "selected":
            want = {f"tsnf_learned_K{results.get('selection', {}).get('K')}",
                    f"nn_H{results.get('nn_selection', {}).get('H')}"}
            names = [n for n in names if n in want]
        jobs_l = []
        for n in names:
            f = fits[n]
            spec = {"kind": "length", "inner": f["law"], "l0": float(f["plant"]["l"]), "span": cfg.l_finetune_span}
            jobs_l.append({**common, "label": n + LFIT_SUFFIX, "group": n, "law": spec, "plant": f["plant"],
                           "p0": list(f["p"]) + [0.0], "lam": float(f.get("lam_eff", common["lam"])),
                           "lam_nominal": float(f.get("lam", cfg.lam)), "max_iter": cfg.l_finetune_iter})
        done = _run_jobs(jobs_l, cfg.workers, log,
                         f"Length fine-tune ({cfg.l_finetune}): l and the damping law together, l within "
                         f"/{1 + cfg.l_finetune_span:g} ... x{1 + cfg.l_finetune_span:g}", cfg.progress_seconds)
        lengths = {}
        for o in done:
            base = o["group"]
            law_l = _make_law(o["law"])
            pl = np.asarray(o["p"])
            l_fit = law_l.length(pl)
            l0 = float(o["law"]["l0"])
            info = {"base": base, "l0": l0, "l": l_fit, "change_pct": 100.0 * (l_fit / l0 - 1.0),
                    "span": cfg.l_finetune_span,
                    "at_bound": bool(abs(math.tanh(float(pl[-1]))) > 0.98),
                    "objective_before": float(fits[base]["objective"]), "objective": float(o["objective"])}
            name = o["label"]
            plant = {**o["plant"], "l": l_fit}
            fits[name] = {**o, "law": o["law"]["inner"], "p": pl[:-1].tolist(), "plant": plant, "l_finetune": info,
                          "starts": []}
            inner = _make_law(fits[name]["law"])
            evaluate(name, inner, pl[:-1], Plant(**plant), inner.n_params + 1)
            v_key = "val_win" if cfg.horizon_s else "val"
            info["val_before"] = results["models"][base]["split"].get(v_key, {}).get("mean")
            info["val"] = results["models"][name]["split"].get(v_key, {}).get("mean")
            lengths[name] = info
            log(f"  {name:<28s} l = {l0:.4f} -> {l_fit:.4f} m ({info['change_pct']:+.2f} %)"
                + (" AT THE BOUND (raise --l-span)" if info["at_bound"] else "")
                + ("" if info["val"] is None or info["val_before"] is None
                   else f", validation RMSE {info['val_before']:.3f} -> {info['val']:.3f} deg"))
        results["l_finetune"] = {"mode": cfg.l_finetune, "span": cfg.l_finetune_span,
                                 "iterations": cfg.l_finetune_iter, "models": lengths}
    if cfg.inertia not in INERTIA_MODES:
        raise ValueError(f"inertia must be one of {INERTIA_MODES}, got {cfg.inertia!r}")
    if cfg.inertia != "none":
        _inertia_stage(cfg, records, id_recs, fits, results, common, evaluate, log)
    results["seconds"] = time.perf_counter() - t_start
    log(f"Identification finished in {_fmt_time(results['seconds'])}")
    results["_predictions"] = predictions
    results["_omegas"] = omegas
    return results


def _inertia_stage(cfg: IdentConfig, records, id_recs, fits: dict, results: dict, common: dict, evaluate, log) -> None:
    """Refit models with the inertia function J = k m L^2 + n (see the module docstring)."""
    geo = np.array([record_geometry(r) for r in id_recs]).reshape(-1, 2)
    known_L = np.isfinite(geo[:, 0])
    masses = np.array([record_geometry(r)[1] for r in records])
    masses = masses[np.isfinite(masses)]
    if not known_L.any():
        log("Inertia function skipped: no identification record has a cable length (set it in the Data tab).")
        return
    m_default = float(np.median(masses)) if masses.size else 1.0
    m_id = np.where(np.isfinite(geo[:, 1]), geo[:, 1], m_default)[known_L]
    L_id = geo[known_L, 0]
    pairs = sorted({(round(float(L), 4), round(float(m), 4)) for L, m in zip(L_id, m_id)})
    fit_n = len(pairs) >= 2
    L_ref = float(np.median(L_id))
    x_ref = float(np.median(m_id * L_id ** 2))
    all_pairs = sorted({(round(float(g[0]), 4), round(float(g[1]) if np.isfinite(g[1]) else m_default, 4))
                        for g in (record_geometry(r) for r in records) if np.isfinite(g[0])})
    log(f"Inertia function J = k m L^2 + n: {len(pairs)} measured (L, m) in the id records "
        + ", ".join(f"({L:g} m, {m:g} kg)" for L, m in pairs)
        + ("" if masses.size else "; no record has a load mass: 1 kg assumed, n is per kg of load")
        + ("" if fit_n else "; one length and mass only: n = 0, only k fitted")
        + (f"; {int((~known_L).sum())} id records without a cable length keep l" if not known_L.all() else ""))
    names = [n for n in fits if not (n.startswith("tsnf_learned") and "_p" in n) and not split_lfit(n)[1]]
    if cfg.inertia == "selected":
        want = {"parametric", f"tsnf_learned_K{results.get('selection', {}).get('K')}",
                f"nn_H{results.get('nn_selection', {}).get('H')}"}
        names = [n for n in names if n in want]
    jobs = []
    for n in names:
        f = fits[n]
        plant = {k: v for k, v in f["plant"].items() if k not in ("inertia_k", "inertia_n", "mass")}
        k0 = float(plant["l"]) / L_ref
        spec = {"kind": "inertia", "inner": f["law"], "k0": k0, "x_ref": x_ref, "span": cfg.inertia_span,
                "fit_n": fit_n}
        jobs.append({**common, "label": n + INERTIA_SUFFIX, "group": n, "law": spec,
                     "plant": {**plant, "mass": m_default}, "p0": list(f["p"]) + [0.0] * (2 if fit_n else 1),
                     "lam": float(f.get("lam_eff", common["lam"])), "lam_nominal": float(f.get("lam", cfg.lam)),
                     "max_iter": cfg.inertia_iter})
    done = _run_jobs(jobs, cfg.workers, log, f"Inertia function ({cfg.inertia}): J = k m L^2 + n and the damping "
                     f"law together, k within /{1 + cfg.inertia_span:g} ... x{1 + cfg.inertia_span:g}",
                     cfg.progress_seconds)
    v_key = "val_win" if cfg.horizon_s else "val"
    out = {}
    for o in done:
        base, name = o["group"], o["label"]
        law_j = _make_law(o["law"])
        pj = np.asarray(o["p"])
        k, n_j = law_j.values(pj)
        m_inner = law_j.law.n_params
        plant = Plant(**{**o["plant"], "inertia_k": k, "inertia_n": n_j})
        q = pj[m_inner:]
        info = {"base": base, "k": k, "n": n_j, "k0": law_j.k0, "x_ref": x_ref, "L_ref": L_ref, "mass": m_default,
                "fit_n": fit_n, "span": cfg.inertia_span, "at_bound": bool(np.any(np.abs(np.tanh(q)) > 0.98)),
                "l_eq": [{"L": L, "m": m, "l_eq": plant.equivalent_length(L, m)} for L, m in all_pairs],
                "objective_before": float(fits[base]["objective"]), "objective": float(o["objective"])}
        fits[name] = {**o, "law": o["law"]["inner"], "p": pj[:m_inner].tolist(), "plant": plant.to_dict(),
                      "inertia": info, "starts": []}
        evaluate(name, law_j.law, pj[:m_inner], plant, law_j.n_params)
        info["val_before"] = results["models"][base]["split"].get(v_key, {}).get("mean")
        info["val"] = results["models"][name]["split"].get(v_key, {}).get("mean")
        out[name] = info
        log(f"  {name:<28s} k = {k:.4f}, n = {n_j:.3e} kg m^2; l_eq "
            + ", ".join(f"{e['l_eq']:.4f} m at L = {e['L']:g} m" for e in info["l_eq"])
            + (" AT THE BOUND (raise --inertia-span)" if info["at_bound"] else "")
            + ("" if info["val"] is None or info["val_before"] is None
               else f", validation RMSE {info['val_before']:.3f} -> {info['val']:.3f} deg"))
    results["inertia"] = {"mode": cfg.inertia, "span": cfg.inertia_span, "iterations": cfg.inertia_iter,
                          "fit_n": fit_n, "pairs": [list(p) for p in pairs], "mass_default": m_default,
                          "models": out}


def _summary(vals: np.ndarray) -> dict[str, float]:
    """Mean, std and a 95 % t-interval of per-record RMSE values."""
    from scipy import stats
    n = int(vals.size)
    mean = float(vals.mean())
    std = float(vals.std(ddof=1)) if n > 1 else 0.0
    half = float(stats.t.ppf(0.975, n - 1) * std / math.sqrt(n)) if n > 1 else float("nan")
    return {"mean": mean, "std": std, "n": n, "ci95_low": mean - half if n > 1 else float("nan"),
            "ci95_high": mean + half if n > 1 else float("nan"), "min": float(vals.min()), "max": float(vals.max())}


__all__ = ["INERTIA_MODES", "INERTIA_SUFFIX", "IdentConfig", "LFIT_SUFFIX", "L_FINETUNE", "auto_omega",
           "fit_damped_sine", "identify", "law_from_result", "split_lfit", "variant_label"]
