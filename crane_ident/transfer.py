"""Transfer: run a model identified on one set of recordings on other recordings, with changed physical constants.

A saved model (``model_store``) is simulated on the records of other sessions (e.g. another cable length or load)
from each record's own initial state and input, and compared with the measurements:

* swing models (phi): driven by the measured cart acceleration of the target record, as in ``analyze.py lab``;
* joint models (x + phi): driven by the target record's servo references through the exact servo replica
  (closed loop), as in ``analyze.py joint``.

The physical constants are changed per record (``Adjustment``):

* pendulum length ``l``: as identified; one value; from the cable length (``l = l_id + c - c_id``: the equivalent
  length moves with the cable, ``c`` the record's measured cable length and ``c_id`` that of the identification);
  or from the small free decays of each target session (``l = g / omega_n0^2``, as the identification calibrates it);
* load mass ``m`` (kg, identification and target; only the ratio ``m'/m`` matters);
* swing damping: the identified law ``d(omega) = rho_d(|omega|) omega`` is a moment per unit of inertia, so it is
  rescaled by an assumption about where it acts: unchanged; a torque at the pivot (``× m l^2 / (m' l'^2)``,
  point-mass inertia); a force at the load proportional to its speed (``× m / m'``); or a given factor;
* joint models: the pendulum reaction and the moving mass follow the load (``kappa = m_p l / k_f``, so
  ``m_p/k_f = kappa / l``: ``m_eq' = m_eq + (kappa/l)(m'/m - 1)``, ``r' = r m_eq (m'/m) / m_eq'``) and the length
  (``kappa = r l m_eq`` per record); the cart friction is unchanged, proportional to the moving mass (normal force),
  or scaled by a factor; the angle-sensor offsets of the identification sessions are not used (0 for the target
  sessions: use fixed sessions, ``<session>_fix``).

Every model is also simulated as identified (no change), so the effect of the adjustment can be seen.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import csv
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .model import DEG, Law, Plant, _logit
from .model_store import SavedModel, _jsonable

L_MODES = (("model", "as identified (inertia models: from L and m)"), ("value", "one value for all records"),
           ("cable", "from the cable length: l_id + (c − c_id)"), ("decay", "from the free decays of each session"),
           ("session", "set in the Data tab (session parameters)"))
DAMPING_MODES = (("keep", "unchanged"), ("pivot", "torque at the pivot: × m l² / (m′ l′²)"),
                 ("load", "force at the load: × m / m′"), ("factor", "× factor"))
FRICTION_MODES = (("keep", "unchanged"), ("mass", "∝ moving mass (normal force)"), ("factor", "× factor"))
VARIANTS = ("adjusted", "identified")
DECAY_MAX_DEG = 6.0
DECAY_FIT_QUALITY = 0.25        # a free decay sets l when its fit RMSE is at most this fraction of its mean amplitude


@dataclass
class Adjustment:
    l_mode: str = "model"
    l_value: float | None = None            # [m], l_mode "value"
    cable_model: float | None = None        # cable length of the identification [m] (None: from the model file)
    mass_model: float | None = None         # load mass of the identification [kg]
    mass_target: float | None = None        # load mass of the target recordings [kg]
    mass_sessions: bool = False             # masses not given: the model file's and each record's session parameter
    damping: str = "keep"
    damping_factor: float = 1.0
    friction: str = "keep"                  # joint models only
    friction_factor: float = 1.0

    def mass_ratio(self, model_mass: float | None = None, record_mass: float | None = None) -> float:
        """m'/m, 1 when either mass is unknown. With ``mass_sessions`` a mass not given here is the model's
        (``model_mass``) or the record's (``record_mass``) load mass from the session parameters."""
        m = self.mass_model or (model_mass if self.mass_sessions else None)
        mt = self.mass_target or (record_mass if self.mass_sessions else None)
        if m and mt and m > 0 and mt > 0:
            return float(mt) / float(m)
        return 1.0

    def is_identity(self) -> bool:
        return (self.l_mode == "model" and self.mass_ratio() == 1.0 and not self.mass_sessions
                and (self.damping in ("keep", "pivot", "load") or self.damping_factor == 1.0)
                and (self.friction in ("keep", "mass") or self.friction_factor == 1.0))

    def describe(self) -> str:
        parts = [dict(L_MODES)[self.l_mode] + (f" = {self.l_value:.4f} m" if self.l_mode == "value" and self.l_value
                                               else "")]
        if self.l_mode == "cable" and self.cable_model is not None:
            parts[-1] += f" (c_id = {self.cable_model:.3f} m)"
        if self.mass_model or self.mass_target or self.mass_sessions:
            def kg(v, what):
                return f"{v:g} kg" if v else (what if self.mass_sessions else "unknown")
            parts.append(f"load {kg(self.mass_model, 'model file')} → {kg(self.mass_target, 'session parameters')}")
        parts.append("damping " + dict(DAMPING_MODES)[self.damping]
                     + (f" {self.damping_factor:g}" if self.damping == "factor" else ""))
        return "; ".join(parts)


@dataclass
class Target:
    """Records of the target sessions, prepared like the model's identification records."""

    family: str
    folders: list[Path]
    records: list                                   # model.Record or joint.JointRecord; name "<session>/<name>"
    session: dict[str, str]                         # record name -> session folder name
    cable: dict[str, float | None]                  # record name -> measured cable length [m]
    key: tuple = ()
    params: dict[str, dict] = field(default_factory=dict)   # record name -> session parameters (dataset.PARAMETERS)
    decay: dict[str, dict] | None = None            # session -> {"l", "n", "fits"} (``session_decay_l``)
    swing_records: list | None = None               # for the free-decay length of joint targets

    def record(self, name: str):
        return next((r for r in self.records if r.name == name), None)

    def measured(self, name: str) -> dict[str, np.ndarray | None]:
        """Measured signals of a record: theta, omega, s, v, a, u (None where not available)."""
        r = self.record(name)
        if r is None:
            return {}
        if self.family == "swing":
            return {"theta": r.y, "omega": r.omega_f, "s": r.s, "v": r.v, "a": r.a, "u": r.u, "a_ref": r.a_ref,
                    "s_ref": r.s_ref}
        d = r.deriv or {}
        return {"theta": r.theta, "omega": d.get("om"), "s": r.s, "v": d.get("v"), "a": d.get("a"), "u": r.u,
                "s_ref": np.where(r.servo, r.s_ref, np.nan), "servo": r.servo}


@dataclass
class ModelRun:
    """One model simulated on the target records, adjusted or as identified."""

    model: SavedModel
    variant: str                                     # "adjusted" or "identified"
    pred: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)      # record -> theta, omega, s, u
    per_record: dict[str, dict[str, Any]] = field(default_factory=dict)       # record -> constants + metrics
    constants: dict[str, Any] = field(default_factory=dict)                   # model-level constants
    warnings: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.model.key}|{self.variant}"


# ----------------------------------------------------------------------------------------------
# Damping and friction with changed constants
# ----------------------------------------------------------------------------------------------
class ScaledLaw(Law):
    """A damping law times a factor (scalar, or one per record: shape (E,))."""

    def __init__(self, law: Law, factor):
        self.law, self.factor = law, np.asarray(factor, dtype=float)
        self.n_params, self.name = law.n_params, law.name
        self.Omega = getattr(law, "Omega", None)

    def evaluator(self, P):
        ev, f = self.law.evaluator(P), self.factor

        class _E:
            @staticmethod
            def d(om):
                return f * ev.d(om)
        return _E()

    def regularization(self, P):
        return self.law.regularization(P)


def _scaled_friction(friction, factor: float):
    from .joint import FrictionLaw

    class ScaledFriction(FrictionLaw):
        name, n_params = friction.name, friction.n_params

        def evaluator(self, P):
            ev = friction.evaluator(P)

            class _E:
                @staticmethod
                def g(z, pos):
                    return factor * ev.g(z, pos)
            return _E()
    return ScaledFriction()


# ----------------------------------------------------------------------------------------------
# Target data
# ----------------------------------------------------------------------------------------------
def session_summary(folder: Path) -> dict | None:
    """Recordings directly in ``folder``: count per split, backend, and the median cable length, pendulum length and
    load mass (session parameters; None when not known) (None: no recordings)."""
    from .dataset import recording_parameters
    counts, backends, n = {}, set(), 0
    values: dict[str, list] = {"cable_length_m": [], "pendulum_length_m": [], "load_mass_kg": []}
    for f in sorted(Path(folder).glob("*.json")):
        if f.name == "session.json" or not f.with_suffix(".npz").is_file():
            continue
        try:
            meta = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "spec" not in meta or meta.get("status") not in ("ok", "manual_finish"):
            continue
        n += 1
        split = meta["spec"].get("split", "?")
        counts[split] = counts.get(split, 0) + 1
        backends.add(str(meta.get("backend", "?")))
        par = recording_parameters(meta)
        for k, vals in values.items():
            if par.get(k) is not None:
                vals.append(float(par[k]))
    if not n:
        return None
    med = {k: float(np.median(v)) if v else None for k, v in values.items()}
    return {"folder": Path(folder), "n": n, "counts": counts, "backends": sorted(backends),
            "cable": med["cable_length_m"], "l": med["pendulum_length_m"], "load_kg": med["load_mass_kg"]}


def _swing_prep(model: SavedModel):
    from .dataset import PrepConfig
    prep = model.data.get("prep") or {}
    return PrepConfig(filter=prep.get("filter"), max_seconds=float(prep.get("max_seconds") or 60.0),
                      theta_sign=prep.get("theta_sign") or "auto")


def _joint_prep(model: SavedModel):
    from .joint import JointPrep
    names = {f.name for f in fields(JointPrep)}
    return JointPrep(**{k: v for k, v in (model.data.get("prep") or {}).items() if k in names})


def target_key(model: SavedModel, folders: Sequence[Path]) -> tuple:
    """Identifies a loaded target: the same key means the records need not be loaded again. It includes the newest
    change of each session's recording metadata, so e.g. a cable length set in the Data tab reloads them."""
    prep = model.data.get("prep") or {}
    stamps = tuple(max((f.stat().st_mtime for f in Path(d).glob("*.json")), default=0.0) for d in folders)
    return (model.family, tuple(str(Path(f).resolve()) for f in folders), json.dumps(_jsonable(prep), sort_keys=True),
            model.l if model.family == "joint" else None, stamps)


def load_target(model: SavedModel, folders: Sequence[str | Path], log: Callable = print) -> Target:
    """The records of the sessions ``folders``, prepared as the model's identification records were (filters,
    record length, angle-sign check per session). Record names get their session: ``<session>/<name>``."""
    folders = [Path(f) for f in folders]
    from .dataset import PARAMETERS
    records, session, cable, params = [], {}, {}, {}
    order = {"id": 0, "val": 1, "test": 2, "friction": 3}
    for i, folder in enumerate(folders):
        if model.family == "swing":
            from .dataset import load_records
            recs = load_records([folder], _swing_prep(model), log=log)
        else:
            from .joint import load_joint_records
            recs, _ = load_joint_records([folder], _joint_prep(model), l=model.l, theta_sign="auto", log=log)
            for r in recs:
                r.session = i
        for r in recs:
            r.name = f"{folder.name}/{r.name}"
            session[r.name] = folder.name
            cable[r.name] = r.meta.get("cable_length_m")
            params[r.name] = {k: r.meta.get(k) for k in PARAMETERS}
        log(f"{folder.name}: {len(recs)} records")
        records += sorted(recs, key=lambda r: (order.get(r.split, 4), r.name))
    return Target(model.family, folders, records, session, cable, key=target_key(model, folders), params=params,
                  swing_records=records if model.family == "swing" else None)


def session_decay_l(target: Target, model: SavedModel, log: Callable = print) -> dict[str, dict]:
    """Equivalent length of every target session from its free decays (all splits): median of ``g / omega_n0^2``
    over the decays whose damped-sine fit is good (fit RMSE at most ``DECAY_FIT_QUALITY`` of the mean amplitude,
    ``l`` within 0.05 ... 5 m). Small decays (start amplitude up to 6 degrees) are used when any passes, as the
    identification calibrates ``l``; else the larger ones (with the first-order amplitude correction of the
    period; ``"large": True`` in the result)."""
    if target.decay is not None:
        return target.decay
    from .dataset import free_decay_part, load_records, start_amplitude
    from .identify import fit_damped_sine
    if target.swing_records is None:
        from .dataset import PrepConfig
        prep = _joint_prep(model)
        target.swing_records = []
        for folder in target.folders:
            for r in load_records([folder], PrepConfig(filter=prep.filter), log=log):
                r.name = f"{folder.name}/{r.name}"
                target.swing_records.append(r)
    fits: dict[str, list] = {}
    for r in target.swing_records:
        # a free decay, or the free swing after a pump (from where it is small, else all of it)
        r = r if r.kind == "free_decay" else (free_decay_part(r, DECAY_MAX_DEG) or free_decay_part(r))
        if r is None:
            continue
        try:
            f = fit_damped_sine(r)
        except Exception as error:      # noqa: BLE001 - one record
            log(f"free-decay fit failed on {r.name}: {error}")
            continue
        amp = start_amplitude(r) * DEG
        good = (f["rmse_deg"] <= DECAY_FIT_QUALITY * max(f["mean_amplitude_deg"], 1e-6)
                and 0.05 <= f["l_eff"] <= 5.0)
        fits.setdefault(r.name.split("/", 1)[0], []).append(
            {"record": r.name, "l_eff": f["l_eff"], "amplitude_deg": amp, "fit_rmse_deg": f["rmse_deg"],
             "small": amp <= DECAY_MAX_DEG, "good": bool(good)})
    out = {}
    for folder in target.folders:
        fs = fits.get(folder.name, [])
        use = [f for f in fs if f["good"] and f["small"]]
        large = not use
        if large:
            use = [f for f in fs if f["good"]]
        ls = [f["l_eff"] for f in use]
        out[folder.name] = {"l": float(np.median(ls)) if ls else None, "n": len(ls), "large": large and bool(ls),
                            "fits": fs, "std": float(np.std(ls, ddof=1)) if len(ls) > 1 else 0.0}
        log(f"{folder.name}: l from {len(ls)} of {len(fs)} free decays"
            + (" (no good small decay: larger ones)" if large and ls else "") + " = "
            + (f"{out[folder.name]['l']:.4f} m" if ls else "–"))
    target.decay = out
    return out


# ----------------------------------------------------------------------------------------------
# Constants per record
# ----------------------------------------------------------------------------------------------
def record_constants(model: SavedModel, target: Target, adj: Adjustment, log: Callable = print) -> dict[str, dict]:
    """Pendulum length, load mass ratio and damping factor of every target record under ``adj``."""
    l_id = model.l
    c_id = adj.cable_model if adj.cable_model is not None else model.cable
    decay = session_decay_l(target, model, log) if adj.l_mode == "decay" else {}
    pl = (model.data.get("plant") or {}) if model.family == "swing" else {}
    inertia = Plant(l=l_id, inertia_k=float(pl["inertia_k"]), inertia_n=float(pl.get("inertia_n", 0.0)),
                    mass=float(pl.get("mass", 1.0))) if pl.get("inertia_k") is not None else None
    out = {}
    for r in target.records:
        ses, c = target.session[r.name], target.cable.get(r.name)
        par = target.params.get(r.name) or {}
        ratio = adj.mass_ratio(model.load_mass, par.get("load_mass_kg"))
        load = adj.mass_target or (par.get("load_mass_kg") if adj.mass_sessions else None)
        l, how = l_id, "as identified"
        if adj.l_mode == "model" and inertia is not None:
            if c is not None:
                m = par.get("load_mass_kg")
                l = inertia.equivalent_length(float(c), m)
                how = (f"J = {inertia.inertia_k:.3f} m L² + {inertia.inertia_n:.2e} at L = {float(c):.3f} m, "
                       + (f"m = {float(m):g} kg" if m else f"m = {inertia.mass:g} kg (not set)"))
            else:
                how = "cable length unknown: as identified"
        elif adj.l_mode == "value":
            if adj.l_value and adj.l_value > 0:
                l, how = float(adj.l_value), "given"
            else:
                how = "no value given: as identified"
        elif adj.l_mode == "cable":
            if c is not None and c_id is not None:
                l, how = l_id + float(c) - float(c_id), f"cable {float(c):.3f} m (c_id {float(c_id):.3f} m)"
            else:
                how = "cable length unknown" + (" (record)" if c is None else " (identification)") + ": as identified"
        elif adj.l_mode == "decay":
            d = decay.get(ses, {})
            if d.get("l"):
                l, how = float(d["l"]), f"{d['n']} free decays of {ses}" + (" (large amplitude)" if d.get("large") else "")
            else:
                how = "no small free decay in the session: as identified"
        elif adj.l_mode == "session":
            if par.get("pendulum_length_m"):
                l, how = float(par["pendulum_length_m"]), "session parameter"
            else:
                how = "not set in the session: as identified"
        if not l > 0.02:
            l, how = l_id, f"non-physical length {l:.3f} m: as identified"
        if adj.damping == "pivot":
            fac = (l_id / l) ** 2 / ratio
        elif adj.damping == "load":
            fac = 1.0 / ratio
        elif adj.damping == "factor":
            fac = float(adj.damping_factor)
        else:
            fac = 1.0
        out[r.name] = {"session": ses, "split": r.split, "cable_m": c, "l": float(l), "l_how": how,
                       "load_kg": load, "mass_ratio": float(ratio), "damping_factor": float(fac)}
    return out


# ----------------------------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------------------------
def _fit_pct(y, yh) -> float:
    den = float(np.linalg.norm(y - np.mean(y)))
    return float(100.0 * (1.0 - np.linalg.norm(y - yh) / den)) if den > 0 else float("nan")


def _groups(records, extra: Callable | None = None) -> dict[tuple, list[int]]:
    """Records simulated together: the same sample time (and the same ``extra(record)``)."""
    g: dict[tuple, list[int]] = {}
    for i, r in enumerate(records):
        g.setdefault((round(float(r.dt), 12), extra(r) if extra else None), []).append(i)
    return g


def simulate_swing(model: SavedModel, target: Target, const: dict[str, dict], variant: str) -> ModelRun:
    from .model import Batch, simulate
    law, p, plant = model.build_swing()
    run = ModelRun(model, variant)
    substeps = int((model.data.get("prep") or {}).get("substeps", 2))
    Omega = getattr(law, "Omega", None)
    for idx in _groups(target.records).values():
        recs = [target.records[i] for i in idx]
        ls = np.array([const[r.name]["l"] for r in recs])
        fac = np.array([const[r.name]["damping_factor"] for r in recs])
        batch = Batch(recs, substeps=substeps)
        th, om = simulate(ScaledLaw(law, fac), np.atleast_2d(p), batch,
                          Plant(l=ls, g=plant.g, linear=plant.linear), return_omega=True)
        for e, r in enumerate(recs):
            yh, omh = th[0, e, :r.n], om[0, e, :r.n]
            run.pred[r.name] = {"theta": yh, "omega": omh}
            peak = float(np.max(np.abs(r.omega_f))) if r.omega_f is not None else float(np.max(np.abs(omh)))
            run.per_record[r.name] = {**const[r.name], "rmse_theta_deg": float(np.sqrt(np.mean((yh - r.y) ** 2)) * DEG),
                                      "fit_theta_pct": _fit_pct(r.y, yh), "peak_omega": peak,
                                      "beyond_Omega": bool(Omega and peak > Omega)}
    beyond = [n for n, v in run.per_record.items() if v["beyond_Omega"]]
    if beyond and Omega:
        run.warnings.append(f"{len(beyond)} records reach |ω| above the law's domain Ω = {Omega:.2f} rad/s "
                            "(the law is extrapolated there)")
    run.constants = {"l_identified": model.l, "linear": plant.linear}
    return run


def simulate_joint(model: SavedModel, target: Target, const: dict[str, dict], adj: Adjustment,
                   variant: str) -> ModelRun:
    from .joint import JointBatch, JointModel, simulate_joint as sim
    jm, p = model.build_joint()
    pr = jm.parts(p)
    run = ModelRun(model, variant)
    m0, r0 = float(pr["m"][0]), float(pr["r"][0])

    def masses(ratio: float) -> tuple[float, float, float]:
        """Moving mass, pendulum reaction and friction factor for the load mass ratio m'/m."""
        m1 = m0 * (1.0 + r0 * (ratio - 1.0))
        r1 = r0 * ratio * m0 / m1
        if r1 >= jm.r_max:
            w = f"pendulum reaction r = {r1:.3f} reaches its bound {jm.r_max}: limited"
            if w not in run.warnings:
                run.warnings.append(w)
            r1 = 0.999 * jm.r_max
        return m1, r1, {"keep": 1.0, "mass": m1 / m0, "factor": float(adj.friction_factor)}[adj.friction]
    n_t = len(target.folders)
    h = jm.harmonics
    cfg = model.data["config"]
    used = []
    for (_, ratio), idx in _groups(target.records, lambda r: round(const[r.name]["mass_ratio"], 12)).items():
        m1, r1, ffac = masses(ratio)
        used.append((m1, r1, ffac, ratio))
        recs = [target.records[i] for i in idx]
        ls = np.array([const[r.name]["l"] for r in recs])
        fac = np.array([const[r.name]["damping_factor"] for r in recs])
        nm = JointModel(_scaled_friction(jm.friction, ffac), ScaledLaw(jm.damping, fac), l=1.0, n_sessions=n_t,
                        harmonics=h, ripple_period=jm.ripple_period, vs_min=jm.vs_min, vs_max=jm.vs_max,
                        r_max=jm.r_max, name=jm.name)
        nm.l = ls
        P = np.concatenate([[math.log(m1), _logit(r1 / jm.r_max)], p[2:3], p[3:3 + 2 * h], np.zeros(n_t),
                            pr["Pf"][0], pr["Pd"][0]])
        batch = JointBatch(recs, substeps=int(cfg.get("substeps", 2)), delay=int(model.data.get("delay", 0)), every=1)
        S, Th, U = sim(nm, np.atleast_2d(P), batch)
        for e, r in enumerate(recs):
            n = r.n
            s_, t_, u_ = S[0, e, :n], Th[0, e, :n], U[0, e, :n]
            eu = (u_ - r.u)[r.servo]
            run.pred[r.name] = {"theta": t_, "s": s_, "u": u_}
            run.per_record[r.name] = {**const[r.name], "m_eq": m1, "r": r1, "friction_factor": ffac,
                                      "rmse_theta_deg": float(np.sqrt(np.mean((t_ - r.theta) ** 2)) * DEG),
                                      "fit_theta_pct": _fit_pct(r.theta, t_),
                                      "rmse_s_mm": float(np.sqrt(np.mean((s_ - r.s) ** 2)) * 1000.0),
                                      "rmse_u_V": float(np.sqrt(np.mean(eu ** 2))) if eu.size else None}
    run.constants = {"l_identified": model.l, "m_eq_identified": m0, "r_identified": r0,
                     "kappa_identified": r0 * model.l * m0}
    for i, k in enumerate(("m_eq", "r", "friction_factor", "mass_ratio")):
        vals = [u[i] for u in used] or [(m0, r0, 1.0, 1.0)[i]]
        run.constants[k] = float(np.mean(vals))
        run.constants[k + "_range"] = (float(min(vals)), float(max(vals)))
    return run


def _unchanged(model: SavedModel, adj: Adjustment, const: dict[str, dict]) -> bool:
    """The adjusted constants are those of the identification on every record."""
    if adj.is_identity():
        return True
    if adj.friction == "factor" and adj.friction_factor != 1.0:
        return False
    return all(math.isclose(c["l"], model.l) and c["mass_ratio"] == 1.0 and c["damping_factor"] == 1.0
               for c in const.values())


def run_models(models: Sequence[SavedModel], target: Target, adj: Adjustment, *, identified: bool = True,
               log: Callable = print) -> list[ModelRun]:
    """Every model on the target records with the adjusted constants, and (``identified``) as identified."""
    runs = []
    for model in models:
        if model.family != target.family:
            raise ValueError(f"{model.name} is a {model.family} model, the records were prepared for {target.family}")
        variants = [("adjusted", adj, record_constants(model, target, adj, log))]
        if identified and not _unchanged(model, adj, variants[0][2]):
            ident = Adjustment()
            variants.append(("identified", ident, record_constants(model, target, ident, log)))
        for variant, a, const in variants:
            run = (simulate_swing(model, target, const, variant) if model.family == "swing"
                   else simulate_joint(model, target, const, a, variant))
            for w in run.warnings:
                log(f"{model.name} ({variant}): {w}")
            runs.append(run)
            m = summary(run)
            log(f"{model.name:<22s} {variant:<10s} angle RMSE " + ", ".join(
                f"{k}: {v['rmse_theta_deg']:.3f}°" for k, v in m["split"].items()))
    return runs


# ----------------------------------------------------------------------------------------------
# Summary and saving
# ----------------------------------------------------------------------------------------------
METRICS = (("rmse_theta_deg", "angle RMSE (°)"), ("fit_theta_pct", "angle fit (%)"), ("rmse_s_mm", "position RMSE (mm)"),
           ("rmse_u_V", "voltage RMSE (V)"))


def _means(rows: list[dict]) -> dict[str, float]:
    out: dict[str, Any] = {"records": len(rows)}
    for k, _ in METRICS:
        vals = [r[k] for r in rows if r.get(k) is not None and math.isfinite(r[k])]
        if vals:
            out[k] = float(np.mean(vals))
            out[k + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


def summary(run: ModelRun) -> dict[str, dict]:
    """Mean metrics of a run per split, per session and over all records."""
    rows = list(run.per_record.values())
    out = {"all": _means(rows), "split": {}, "session": {}}
    for s in ("id", "val", "test", "friction"):
        sel = [r for r in rows if r["split"] == s]
        if sel:
            out["split"][s] = _means(sel)
    for ses in dict.fromkeys(r["session"] for r in rows):
        sel = [r for r in rows if r["session"] == ses]
        out["session"][ses] = {**_means(sel), "l": float(np.mean([r["l"] for r in sel])),
                               "l_min": float(min(r["l"] for r in sel)), "l_max": float(max(r["l"] for r in sel)),
                               "damping_factor": float(np.mean([r["damping_factor"] for r in sel]))}
    return out


def save_comparison(runs: Sequence[ModelRun], target: Target, adj: Adjustment, out: Path | None = None) -> Path:
    """``<data folder>/results/transfer_<time>/``: transfer_results.json (settings, constants, metrics),
    transfer_predictions.npz (measured and simulated signals), per_record.csv and the model files used."""
    from .dataset import run_dir
    out = Path(out) if out else run_dir(target.folders, "transfer")
    out.mkdir(parents=True, exist_ok=True)
    models = {r.model.key: r.model for r in runs}
    for i, m in enumerate(models.values()):
        m.save(out / "models" / f"{i:02d}_{m.name}.json")
    res = {"created": datetime.now().isoformat(timespec="seconds"), "family": target.family,
           "sessions": [str(f) for f in target.folders], "adjustment": asdict(adj), "adjustment_text": adj.describe(),
           "models": [{"key": k, "name": m.name, "label": m.label, "source": m.data.get("source"),
                       "physical": m.data.get("physical")} for k, m in models.items()],
           "decay_lengths": target.decay,
           "records": [{"name": r.name, "session": target.session[r.name], "split": r.split, "kind": r.kind,
                        "n": r.n, "dt": r.dt, "cable_m": target.cable.get(r.name),
                        "parameters": target.params.get(r.name)} for r in target.records],
           "runs": [{"model": r.model.name, "key": r.model.key, "variant": r.variant, "constants": r.constants,
                     "warnings": r.warnings, "summary": summary(r), "per_record": r.per_record} for r in runs]}
    (out / "transfer_results.json").write_text(json.dumps(_jsonable(res), indent=1), encoding="utf-8")
    arrays = {}
    for r in target.records:
        for k, v in target.measured(r.name).items():
            if v is not None:
                arrays[f"measured|{k}|{r.name}"] = np.asarray(v)
    for run in runs:
        for rec, sig in run.pred.items():
            for k, v in sig.items():
                arrays[f"{run.model.name}|{run.variant}|{k}|{rec}"] = v
    np.savez_compressed(out / "transfer_predictions.npz", **arrays)
    keys = ["model", "variant", "record", "session", "split", "cable_m", "l", "l_how", "load_kg", "mass_ratio",
            "damping_factor", "m_eq", "r", "friction_factor"] + \
           [k for k, _ in METRICS]
    with open(out / "per_record.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for run in runs:
            for rec, row in run.per_record.items():
                w.writerow({"model": run.model.name, "variant": run.variant, "record": rec, **row})
    return out


__all__ = ["Adjustment", "DAMPING_MODES", "FRICTION_MODES", "L_MODES", "METRICS", "ModelRun", "ScaledLaw", "Target",
           "load_target", "record_constants", "run_models", "save_comparison", "session_decay_l", "session_summary",
           "simulate_joint", "simulate_swing", "summary"]
