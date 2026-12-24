"""Saved models: every identified model as one self-contained JSON file that can be loaded again.

Every analysis writes ``<run folder>/models/<name>.json`` for each of its models (``analyze.py lab`` and
``synthetic``: the swing models; ``analyze.py joint``: the cart + swing models). A model file holds everything
needed to simulate the model on other recordings, without the run folder:

* ``family``     ``"swing"`` (phi only, driven by the measured cart acceleration) or ``"joint"`` (cart + swing,
                 driven by the commanded voltage through the servo replica)
* the structure and the fitted parameters (``law`` + ``p`` + ``plant`` for a swing model; ``spec``, ``config``,
  ``V``, ``Omega``, ``n_sessions``, ``delay``, knots and ``p`` for a joint model)
* ``physical``   the physical constants of the identification: equivalent pendulum length ``l`` [m], cable
                 length [m] when it was measured or set, the load mass [kg] and the pendulum length set in the Data
                 tab (session parameters), and for a joint model the moving mass ``m_eq`` [V s^2/m] and the
                 pendulum reaction ``kappa`` [V s^2] (``r = kappa / (l m_eq)``)
* ``prep``       how the recordings were turned into records (derivative filters, record length), so other
                 recordings are prepared the same way
* ``source``     the run folder, the recording sessions, backend, record counts; ``metrics`` its errors per split

Older runs (written before the model files) are read from their ``results.json`` / ``joint_results.json``
directly (``models_in``), so every analysis made so far can be loaded too.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

FORMAT = "igor_ident.model"
VERSION = 1
MODELS_DIR = "models"
RESULT_FILES = {"results.json": "swing", "joint_results.json": "joint"}
LINEAR_MODELS = ("local_logdec", "local_fitted", "oracle_local")      # small-angle swing models


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _median(values: Iterable) -> float | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.median(vals)) if vals else None


def _created(path: Path) -> str:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    except OSError:
        return ""


def _run_settings(folder: Path) -> dict:
    try:
        return json.loads((Path(folder) / "run_settings.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


# ----------------------------------------------------------------------------------------------
# Swing (phi) models
# ----------------------------------------------------------------------------------------------
def swing_law_spec(name: str, entry: dict, cfg: dict) -> dict | None:
    """The ``identify._make_law`` spec of one ``results['models']`` entry (None for a model without a law)."""
    lawd = entry.get("law", {})
    if name == "oracle_exact":
        return {"kind": "oracle"}
    if "xi" in lawd:
        mf = "triangular"
        if lawd.get("membership") == "gaussian":
            mf = "gaussian-learned" if lawd.get("learn_width") else "gaussian"
        return {"kind": "triangular", "K": int(lawd["K"]), "Omega": float(lawd["Omega"]),
                "learn": bool(lawd["learn_knots"]), "dmin": cfg["dmin"], "dmax": cfg["dmax"], "delta": cfg["delta"],
                "knots": list(lawd["xi"]), "membership": mf, "width": lawd.get("width0"),
                "consequent": lawd.get("consequent", "constant")}
    if "w1" in lawd:
        return {"kind": "neural", "H": int(lawd["H"]), "Omega": float(lawd["Omega"]), "dmin": cfg["dmin"],
                "dmax": cfg["dmax"], "layers": int(lawd.get("layers", 1))}
    if "beta_v" in lawd:
        return {"kind": "parametric"}
    if "d" in lawd:
        return {"kind": "constant", "dmin": cfg["dmin"], "dmax": cfg["dmax"]}
    return None


def swing_label(name: str, res: dict) -> str:
    from .identify import split_lfit, variant_label
    from .results_viewer import BASE_MODELS
    base, lfit = split_lfit(name)
    if lfit:
        return swing_label(base, res).replace(" (selected)", "") + variant_label(name, res["models"].get(name))
    if name in BASE_MODELS:
        return BASE_MODELS[name][0]
    if name.startswith("nn_H"):
        H = int(name.split("H")[-1])
        return f"Neural net, H={H}" + (" (selected)" if H == res.get("nn_selection", {}).get("H") else "")
    if name.startswith("tsnf_"):
        K = int(name.split("K")[-1])
        learned = name.startswith("tsnf_learned")
        return (f"PI-TS {'learned' if learned else 'fixed'}, K={K}"
                + (" (selected)" if learned and K == res.get("selection", {}).get("K") else ""))
    return name


def swing_models(res: dict, folder: Path | None = None) -> list[dict]:
    """Model files (dicts) of every swing model of a results dict (``results.json``)."""
    cfg = res["config"]
    cal = res.get("calibration", {})
    l_id = float(cal.get("l_eff") or cfg["l"])
    records = res.get("records", [])
    metas = [r.get("meta", {}) for r in records]
    sessions = sorted({Path(m["file"]).parent.name for m in metas if m.get("file")})
    backends = sorted({str(m.get("backend")) for m in metas if m.get("backend")})
    dts = [float(r["duration_s"]) / max(int(r["n"]), 1) for r in records if r.get("n")]
    settings = _run_settings(folder) if folder else {}
    prep = {"filter": cfg.get("filter"), "max_seconds": (settings.get("preparation") or {}).get("max_seconds", 60.0),
            "theta_sign": (settings.get("preparation") or {}).get("theta_sign", "auto"),
            "dt": float(np.median(dts)) if dts else None, "substeps": int(cfg.get("substeps", 2))}
    selected = {f"tsnf_learned_K{res.get('selection', {}).get('K')}", f"nn_H{res.get('nn_selection', {}).get('H')}"}
    analysis = "synthetic" if cfg.get("synthetic") else "lab"
    out = []
    for name, entry in res["models"].items():
        spec = swing_law_spec(name, entry, cfg)
        if spec is None:
            continue
        plant = entry.get("plant") or {"l": float(cfg["l"]), "linear": name in LINEAR_MODELS}
        out.append({
            "format": FORMAT, "version": VERSION, "family": "swing", "name": name, "label": swing_label(name, res),
            "selected": name in selected,
            "law": spec, "p": [float(v) for v in entry.get("p", [])], "n_params": int(entry.get("n_params", 0)),
            "plant": {"l": float(plant["l"]), "g": float(plant.get("g", 9.81)), "linear": bool(plant["linear"]),
                      **{k: float(plant[k]) for k in ("inertia_k", "inertia_n", "mass") if plant.get(k) is not None}},
            "Omega": float(res.get("Omega", spec.get("Omega", 2.0))),
            "physical": {"l": l_id, "cable_length_m": _median(m.get("cable_length_m") for m in metas),
                         "load_mass_kg": _median(m.get("load_mass_kg") for m in metas),
                         "pendulum_length_set_m": _median(m.get("pendulum_length_m") for m in metas)},
            "prep": prep,
            "metrics": entry.get("split", {}),
            "law_values": entry.get("law", {}),
            "source": {"folder": str(folder) if folder else None, "analysis": analysis, "sessions": sessions,
                       "backends": backends, "records": {s: sum(r["split"] == s for r in records)
                                                         for s in ("id", "val", "test")},
                       "created": _created(Path(folder) / "results.json") if folder else ""},
        })
    return out


# ----------------------------------------------------------------------------------------------
# Joint (x + phi) models
# ----------------------------------------------------------------------------------------------
JOINT_LABEL = {"const": "Coulomb+viscous / constant d", "parametric": "Stribeck / parametric d"}


def joint_models(res: dict, folder: Path | None = None) -> list[dict]:
    """Model files (dicts) of every joint model of a joint results dict (``joint_results.json``)."""
    cfg = res["config"]
    l_id = float((res.get("calibration") or {}).get("l_eff") or cfg["l"])
    selected = {v["model"] for v in res.get("selection", {}).values()}
    records = res.get("records", [])
    out = []
    for name, m in res["models"].items():
        params = m.get("params", {})
        fam = m.get("family", "")
        label = JOINT_LABEL.get(fam) or (f"PI-TS, K={m.get('size')}" if fam == "ts" else
                                         f"Neural nets, H={m.get('size')}" if fam == "nn" else name)
        out.append({
            "format": FORMAT, "version": VERSION, "family": "joint", "name": name,
            "label": label + (" (selected)" if name in selected else ""), "selected": name in selected,
            "spec": m["spec"], "knots_f": m.get("knots_f"), "knots_d": m.get("knots_d"),
            "p": [float(v) for v in m["p"]], "n_params": int(m.get("n_params", len(m["p"]))),
            "config": cfg, "V": float(res["V"]), "Omega": float(res["Omega"]), "n_sessions": int(res["n_sessions"]),
            "delay": int(res.get("delay", 0)),
            "physical": {"l": l_id, "cable_length_m": _median(r.get("cable_length_m") for r in records),
                         "load_mass_kg": _median(r.get("load_mass_kg") for r in records),
                         "pendulum_length_set_m": _median(r.get("pendulum_length_m") for r in records),
                         "m_eq": params.get("m_eq"), "kappa": params.get("kappa"), "r": params.get("r")},
            "prep": res.get("prep") or {},
            "metrics": m.get("metrics", {}),
            "law_values": params,
            "source": {"folder": str(folder) if folder else None, "analysis": "joint",
                       "sessions": sorted(res.get("sessions", {})),
                       "records": {s: sum(r["split"] == s for r in records) for s in ("id", "val", "test")},
                       "created": _created(Path(folder) / "joint_results.json") if folder else ""},
        })
    return out


# ----------------------------------------------------------------------------------------------
# Saved model
# ----------------------------------------------------------------------------------------------
@dataclass
class SavedModel:
    """One model as saved in a model file (``data``); ``path``: the file (None: read from a results file)."""

    data: dict
    path: Path | None = None

    @property
    def family(self) -> str:
        return self.data["family"]

    @property
    def name(self) -> str:
        return self.data["name"]

    @property
    def label(self) -> str:
        return self.data.get("label", self.name)

    @property
    def l(self) -> float:
        """Pendulum length the model was identified with [m]."""
        if self.family == "swing":
            return float(self.data["plant"]["l"])
        return float(self.data["config"]["l"])

    @property
    def cable(self) -> float | None:
        return (self.data.get("physical") or {}).get("cable_length_m")

    @property
    def load_mass(self) -> float | None:
        """Load mass of the identification [kg] (set in the Data tab), None when unknown."""
        return (self.data.get("physical") or {}).get("load_mass_kg")

    @property
    def folder(self) -> Path | None:
        f = (self.data.get("source") or {}).get("folder")
        return Path(f) if f else None

    @property
    def key(self) -> str:
        return f"{self.folder or self.path}::{self.name}"

    def build_swing(self):
        """(law, p, plant) of a swing model."""
        from .identify import _make_law
        from .model import Plant
        if self.family != "swing":
            raise ValueError(f"{self.name} is a {self.family} model")
        pl = self.data["plant"]
        return (_make_law(self.data["law"]), np.asarray(self.data["p"], dtype=float),
                Plant(l=float(pl["l"]), g=float(pl.get("g", 9.81)), linear=bool(pl.get("linear", False)),
                      **{k: float(pl[k]) for k in ("inertia_k", "inertia_n", "mass") if pl.get(k) is not None}))

    def build_joint(self):
        """(JointModel, p) of a joint model."""
        from .joint import rebuild_model
        if self.family != "joint":
            raise ValueError(f"{self.name} is a {self.family} model")
        d = self.data
        res = {"config": d["config"], "V": d["V"], "Omega": d["Omega"], "n_sessions": d["n_sessions"],
               "models": {self.name: {"spec": d["spec"], "knots_f": d.get("knots_f"), "knots_d": d.get("knots_d"),
                                      "p": d["p"]}}}
        return rebuild_model(self.name, res)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_jsonable(self.data), indent=1), encoding="utf-8")
        return path


def load_model(path: str | Path) -> SavedModel:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise ValueError(f"{path.name} is not an igor_ident model file (format {data.get('format')!r})")
    return SavedModel(data, path)


def _write(models: list[dict], out: Path) -> list[Path]:
    d = Path(out) / MODELS_DIR
    files = []
    for m in models:
        files.append(SavedModel(m).save(d / f"{m['name']}.json"))
    return files


def export_swing(res: dict, out: Path) -> list[Path]:
    """``<out>/models/<name>.json`` for every swing model of ``res`` (as written to results.json)."""
    return _write(swing_models(res, Path(out)), out)


def export_joint(res: dict, out: Path) -> list[Path]:
    """``<out>/models/<name>.json`` for every joint model of ``res`` (as written to joint_results.json)."""
    return _write(joint_models(res, Path(out)), out)


def models_in(folder: str | Path) -> list[SavedModel]:
    """The models of one run folder: its model files, else read from its results file (older runs)."""
    folder = Path(folder)
    files = sorted((folder / MODELS_DIR).glob("*.json")) if (folder / MODELS_DIR).is_dir() else []
    out = []
    for f in files:
        try:
            out.append(load_model(f))
        except (OSError, ValueError, json.JSONDecodeError, KeyError):
            continue
    if out:
        return _ordered(out)
    for fname, family in RESULT_FILES.items():
        f = folder / fname
        if f.is_file():
            res = json.loads(f.read_text(encoding="utf-8"))
            dicts = swing_models(res, folder) if family == "swing" else joint_models(res, folder)
            return _ordered([SavedModel(d) for d in dicts])
    return []


def _ordered(models: list[SavedModel]) -> list[SavedModel]:
    from .results_viewer import Results
    if models and models[0].family == "swing":
        order = Results._order([m.name for m in models])
    else:
        rank = {"const": 0, "parametric": 1, "ts": 2, "nn": 3}

        def key(n):
            fam, _, size = n.partition("_")
            return (rank.get(fam, 4), int(size[1:]) if size[1:].isdigit() else 0)
        order = sorted((m.name for m in models), key=key)
    by = {m.name: m for m in models}
    return [by[n] for n in order]


def run_folders(roots: Sequence[str | Path]) -> list[Path]:
    """Run folders below ``roots`` with identified models (results.json or joint_results.json), newest first.
    Model files elsewhere are opened one by one (``load_model``)."""
    found: set[Path] = set()
    for r in roots:
        r = Path(r)
        if not r.is_dir():
            continue
        for fname in RESULT_FILES:
            found |= {p.parent for p in r.rglob(fname)}

    def stamp(f: Path) -> float:
        return max((f / n).stat().st_mtime for n in RESULT_FILES if (f / n).is_file())
    return sorted(found, key=stamp, reverse=True)


__all__ = ["FORMAT", "MODELS_DIR", "SavedModel", "export_joint", "export_swing", "joint_models", "load_model",
           "models_in", "run_folders", "swing_law_spec", "swing_models"]
