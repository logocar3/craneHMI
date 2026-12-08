"""Deterministic multi-scenario evaluation of one frozen actor (evaluator side).

Each scenario group runs all of its episodes as one batch on the evaluation
device, with the exact seeds of the request. Seeds fix the initial states, the
per-episode parameter draws and the sensor-noise streams (the simulator's
counter RNG), so a candidate and the verified best see identical cases. The
actor acts deterministically (SAC: TanhNormal location; TD3: actor output).

Velocities are read from the simulator *for evaluation diagnostics only*; the
policy receives exactly its usual measured-history observation.
"""
from __future__ import annotations

from dataclasses import asdict
import csv
import json
import math
from pathlib import Path
import time

import torch

from .checkpoints import load_actor_snapshot, write_json_atomic
from .config import resolve_device
from .protection_config import ScenarioSpec
from .protection_gate import summarize
from .torchrl_env import TorchRLCartPoleEnv


class ProtectionEvaluationCancelled(RuntimeError):
    pass


def _parameter_sample(simulator, row):
    values = {}
    for name, tensor in simulator.episode_parameters.items():
        value = tensor[row].item()
        values[name] = float(value) if isinstance(value, float) else int(value)
    values["input_delay_samples"] = float(simulator.episode_delay[row].item())
    for name, tensor in getattr(simulator, "spatial_episode_info", dict)().items():
        values[name] = float(tensor[row].item())
    return values


def evaluate_scenario(actor, scenario: ScenarioSpec, seeds, *, device, dtype=torch.float32, stop_requested=None):
    """Per-episode rows for one scenario group."""
    count = len(seeds)
    environment = asdict(scenario.environment)
    extras = {}
    if scenario.randomization:
        extras["parameter_randomization"] = dict(scenario.randomization)
    if scenario.friction_scale_range is not None:
        extras["friction_scale_range"] = tuple(scenario.friction_scale_range)
    env = TorchRLCartPoleEnv(scenario.simulator, num_envs=count, device=device, dtype=dtype, seed=int(seeds[0]),
                             reward_config=scenario.reward, **environment, **extras)
    current = env.reset(seeds=torch.tensor(seeds, device=device, dtype=torch.int64))
    simulator = env.simulator
    dt = scenario.simulator.control_dt
    alive_steps = torch.zeros(count, device=device)
    abs_x = torch.zeros(count, device=device)
    abs_phi = torch.zeros(count, device=device)
    abs_dphi = torch.zeros(count, device=device)
    u_squared = torch.zeros(count, device=device)
    first_upright = torch.full((count,), -1, dtype=torch.int64, device=device)
    nonfinite = torch.zeros(count, dtype=torch.bool, device=device)
    parameters = [_parameter_sample(simulator, row) for row in range(count)]
    with torch.inference_mode():
        for index in range(1, env.max_steps + 1):
            if index % 64 == 1 and stop_requested is not None and stop_requested():
                raise ProtectionEvaluationCancelled("Protection evaluation was cancelled")
            alive = ~current["done"].reshape(-1)
            from .algorithms import actor_action
            action = actor_action(actor, current["observation"], deterministic=True)
            current = env.step(current.set("action", action))["next"]
            measured = simulator.measurement
            phi = torch.atan2(torch.sin(measured[:, 1]), torch.cos(measured[:, 1]))
            weight = alive.to(abs_x.dtype)
            alive_steps += weight
            abs_x += measured[:, 0].abs() * weight
            abs_phi += phi.abs() * weight
            abs_dphi += simulator.state[:, 3].abs().to(abs_x.dtype) * weight
            volts = action.reshape(-1) * simulator.voltage_limit
            u_squared += volts.square().to(abs_x.dtype) * weight
            upright = alive & (phi.abs() <= env.success_angle + 1e-7)
            first_upright = torch.where((first_upright < 0) & upright, torch.full_like(first_upright, index),
                                        first_upright)
            nonfinite |= alive & ~(torch.isfinite(simulator.state).all(-1) & torch.isfinite(measured).all(-1))
            if device.type == "cpu" and bool(current["done"].all()):
                break
    final = {key: current[key].reshape(count).detach().cpu() for key in
             ("final_success", "max_hold_time", "episode_return", "step_count", "rail_hit",
              "clearance_violation", "truncated", "terminated")}
    steps = alive_steps.clamp(min=1).cpu()
    rows = []
    for row, seed in enumerate(seeds):
        rail, clearance = bool(final["rail_hit"][row]), bool(final["clearance_violation"][row])
        reason = ("non_finite" if bool(nonfinite[row]) else "rail_contact" if rail else
                  "operating_boundary" if clearance else "time_limit" if bool(final["truncated"][row]) else
                  "terminated" if bool(final["terminated"][row]) else "running")
        upright = int(first_upright[row].item())
        success = bool(final["final_success"][row]) and not bool(nonfinite[row])
        rows.append({
            "group": scenario.name, "scenario_index": scenario.index, "seed": int(seed),
            "success": success, "swingup_time_s": upright * dt if upright > 0 else None,
            "stable_time_s": float(final["max_hold_time"][row]),
            "boundary_violation": rail or clearance, "rail_contact": rail, "operating_boundary": clearance,
            "termination_reason": reason, "duration_s": int(final["step_count"][row]) * dt,
            "mean_abs_x": float(abs_x[row].item() / steps[row]), "mean_abs_phi": float(abs_phi[row].item() / steps[row]),
            "mean_abs_dphi": float(abs_dphi[row].item() / steps[row]),
            "mean_u_squared": float(u_squared[row].item() / steps[row]),
            "return": float(final["episode_return"][row]), "physical_parameters": parameters[row],
        })
    return rows


def evaluate_suite(actor, scenarios, seed_base, *, device="cpu", dtype=torch.float32, stop_requested=None):
    device = resolve_device(device) if isinstance(device, str) else device
    rows = []
    for scenario in scenarios:
        rows.extend(evaluate_scenario(actor, scenario, scenario.seeds(seed_base), device=device, dtype=dtype,
                                      stop_requested=stop_requested))
    return rows


def _write_outputs(output: Path, rows, summary, header):
    output.mkdir(parents=True, exist_ok=True)
    fields = [key for key in rows[0] if key != "physical_parameters"] + ["physical_parameters"] if rows else []
    temporary = output / "episodes.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "physical_parameters": json.dumps(row["physical_parameters"], sort_keys=True)})
    temporary.replace(output / "episodes.csv")
    write_json_atomic(output / "summary.json", {**header, "groups": summary})


def evaluate_protection_request(request, *, device="cpu", stop_requested=None):
    """Evaluator entry point for ``kind: protection`` requests."""
    if request.get("schema_version") != 1 or request.get("kind") != "protection":
        raise ValueError("Unsupported protection evaluation request")
    selected = resolve_device(device)
    actor, info, config = load_actor_snapshot(request["snapshot_path"], selected)
    for key, expected in (("snapshot_id", info["checkpoint_id"]), ("config_hash", info["config_hash"]),
                          ("run_id", info.get("run_id"))):
        if request.get(key) != expected:
            raise ValueError(f"Protection request does not identify the published actor ({key})")
    torch.set_num_threads(config.training.torch_threads)
    scenarios = [ScenarioSpec.from_dict(item) for item in request["scenarios"]]
    started = time.perf_counter()
    rows = evaluate_suite(actor, scenarios, int(request["seed_base"]), device=selected,
                          dtype=getattr(torch, config.training.dtype), stop_requested=stop_requested)
    for row in rows:
        for key, value in row.items():
            if isinstance(value, float) and not math.isfinite(value):
                row[key] = None
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    summary = summarize(groups)
    header = {key: request.get(key) for key in ("request_id", "phase", "snapshot_id", "suite_fingerprint",
                                                "seed_base", "snapshot_transitions")}
    header.update(device=str(selected), evaluation_seconds=time.perf_counter() - started, deterministic=True)
    if request.get("output_dir"):
        _write_outputs(Path(request["output_dir"]), rows, summary, header)
    return {"schema_version": 1, "kind": "protection", "status": "complete", **header,
            "run_id": request.get("run_id"), "config_hash": request.get("config_hash"),
            "groups": summary, "episodes": rows}


__all__ = ["ProtectionEvaluationCancelled", "evaluate_protection_request", "evaluate_scenario", "evaluate_suite"]
