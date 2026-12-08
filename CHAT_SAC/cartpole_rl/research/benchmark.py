"""Reproducible throughput measurements and an honest local runtime doctor.

Heavy dependencies are imported inside operations so the doctor can explain a
missing installation. CUDA synchronization occurs only at timing/inspection
boundaries. A requested unavailable CUDA device is reported as unavailable,
never silently replaced by CPU measurements.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import time
from typing import Any


CORE_PACKAGES = ("torch", "torchrl", "tensordict", "numpy", "PyYAML", "tensorboard")
TOOL_PACKAGES = ("PySide6", "PySide6-Essentials", "shiboken6", "pyqtgraph", "pytest",
                 "imageio", "imageio-ffmpeg", "optuna", "mlflow", "mlflow-skinny")
TESTED_CORE = {"torch": "2.15.0", "torchrl": "0.15.0", "tensordict": "0.15.2"}


def dependency_versions():
    versions = {}
    for name in CORE_PACKAGES + TOOL_PACKAGES:
        candidates = {"PySide6": ("PySide6", "PySide6-Essentials"),
                      "mlflow": ("mlflow", "mlflow-skinny")}.get(name, (name,))
        versions[name] = None
        for candidate in candidates:
            try:
                versions[name] = importlib.metadata.version(candidate)
                break
            except importlib.metadata.PackageNotFoundError:
                pass
    return versions


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _cuda_report():
    import torch

    available = torch.cuda.is_available()
    devices = []
    if available:
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append({"index": index, "name": properties.name,
                            "capability": list(torch.cuda.get_device_capability(index)),
                            "total_memory_bytes": properties.total_memory})
    return {"available": available, "pytorch_cuda_runtime": torch.version.cuda, "devices": devices}


def _resolve_requested_device(value):
    import torch

    if value == "cpu":
        return torch.device("cpu"), None
    try:
        device = torch.device(value)
    except (RuntimeError, ValueError) as error:
        return None, str(error)
    if device.type != "cuda":
        return None, "Only CPU and CUDA benchmark devices are supported"
    if not torch.cuda.is_available():
        return None, "CUDA is unavailable; no GPU measurement was performed"
    index = torch.cuda.current_device() if device.index is None else device.index
    if not 0 <= index < torch.cuda.device_count():
        return None, f"CUDA device index {index} is unavailable"
    return torch.device("cuda", index), None


class _Timer:
    def __init__(self, device):
        self.device = device
        self.events = None

    def start(self):
        import torch

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            with torch.cuda.device(self.device):
                self.events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                self.events[0].record()
        self.started = time.perf_counter()

    def finish(self):
        import torch

        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                self.events[1].record()
            torch.cuda.synchronize(self.device)
        wall = time.perf_counter() - self.started
        result = {"wall_seconds": wall, "cuda_event_seconds": None,
                  "allocated_memory_bytes": None, "reserved_memory_bytes": None,
                  "peak_allocated_memory_bytes": None}
        if self.device.type == "cuda":
            result.update(cuda_event_seconds=self.events[0].elapsed_time(self.events[1]) / 1000,
                          allocated_memory_bytes=torch.cuda.memory_allocated(self.device),
                          reserved_memory_bytes=torch.cuda.memory_reserved(self.device),
                          peak_allocated_memory_bytes=torch.cuda.max_memory_allocated(self.device))
        return result


def _initial_states(num_envs, seed, simulator):
    import numpy as np

    random = np.random.default_rng(seed).uniform(-1.0, 1.0, size=(num_envs, 4))
    spread = min(.05, .1 * simulator.position_limit)
    random *= np.array([spread, .02, .05, .02])
    random[:, 2] += math.pi
    return random


def _commands(count, num_envs, dt):
    import numpy as np

    time_values = np.arange(count, dtype=float)[:, None] * dt
    phases = np.arange(num_envs, dtype=float)[None, :] * (2 * math.pi / num_envs)
    return 4.0 * np.sin(2 * math.pi * time_values + phases)


def _record(phase, backend, device, count, steps, warmup, scale, dtype, timing,
            *, completed_episodes=0, updates=0, transitions=None):
    frames = steps * count if transitions is None else transitions
    seconds = timing["wall_seconds"]
    return {"status": "measured", "phase": phase, "backend": backend, "device": str(device),
            "num_envs": count, "steps_per_environment": steps, "warmup_steps_excluded": warmup,
            "friction_scale": scale, "dtype": dtype, "transitions": frames,
            "transitions_per_second": frames / seconds if frames else None,
            "gradient_updates": updates, "updates_per_second": updates / seconds if updates else None,
            "completed_episodes": int(completed_episodes), **timing}


def benchmark_reference(simulator, *, steps, warmup, seed, friction_scale, num_envs=1):
    """Original scalar reference, deliberately bounded to a tractable CPU count."""
    import torch
    from ..physics import CartPoleSimulator

    initial = _initial_states(num_envs, seed, simulator)
    commands = _commands(max(steps, warmup), num_envs, simulator.control_dt)
    references = [CartPoleSimulator(simulator, seed + index) for index in range(num_envs)]

    def reset_all():
        for index, reference in enumerate(references):
            reference.reset(seed=seed + index, initial_state=initial[index])

    def run(count):
        completed = 0
        for tick in range(count):
            for index, reference in enumerate(references):
                reference.step_voltage(float(commands[tick, index]))
                if reference.rail_hit:
                    completed += 1
                    reference.reset(initial_state=initial[index])
        return completed

    reset_all()
    run(warmup)
    reset_all()
    timer = _Timer(torch.device("cpu")); timer.start()
    completed = run(steps)
    timing = timer.finish()
    return _record("simulation", "original_cpu_reference", "cpu", num_envs, steps,
                   warmup, friction_scale, "float64", timing, completed_episodes=completed)


def benchmark_simulation(simulator, *, device, num_envs, steps, warmup, seed,
                         friction_scale, dtype):
    import torch
    from .batched_physics import BatchedCartPoleSimulator

    initial = torch.as_tensor(_initial_states(num_envs, seed, simulator), device=device, dtype=dtype)
    commands = torch.as_tensor(_commands(max(steps, warmup), num_envs, simulator.control_dt),
                                device=device, dtype=dtype)
    physics = BatchedCartPoleSimulator(simulator, num_envs, device=device, dtype=dtype, seed=seed,
                                       compile_physics=False)

    def run(count):
        for tick in range(count):
            physics.step_voltage(commands[tick])
            physics.reset(mask=physics.rail_hit, initial_state=initial)

    physics.reset(seeds=seed, initial_state=initial)
    run(warmup)
    physics.reset(seeds=seed, initial_state=initial)
    ids = physics.episode_ids.clone()
    timer = _Timer(device); timer.start()
    run(steps)
    timing = timer.finish()
    # Inspection is outside the measured hot loop and after the CUDA boundary.
    completed = int((physics.episode_ids - ids).sum().item())
    result = _record("simulation", "batched_torch", device, num_envs, steps, warmup,
                      friction_scale, str(dtype).removeprefix("torch."), timing,
                      completed_episodes=completed)
    result["control_flow"] = "fixed_masked_tensor_loops" if device.type == "cuda" else "adaptive_cpu_batch_control"
    result["compile_physics"] = False
    return result


def _make_env(simulator, device, num_envs, dtype, seed):
    from .torchrl_env import TorchRLCartPoleEnv

    return TorchRLCartPoleEnv(simulator, num_envs=num_envs, device=device, dtype=dtype, seed=seed,
                              compile_physics=False)


def _transition(current, action, following):
    from tensordict import TensorDict

    return TensorDict({"observation": current["observation"], "action": action,
                       "next": following.select("observation", "reward", "done", "terminated", "truncated")},
                      batch_size=current.batch_size, device=current.device)


def benchmark_collection(simulator, *, device, num_envs, steps, warmup, seed,
                         friction_scale, dtype, hidden_sizes=(128,128)):
    import torch
    from .sac import actor_action, build_actor

    torch.manual_seed(seed)
    env = _make_env(simulator, device, num_envs, dtype, seed)
    actor = build_actor(env.obs_size, hidden_sizes=hidden_sizes, device=device)

    def run(current, count):
        with torch.no_grad():
            for _ in range(count):
                current["action"] = actor_action(actor, current["observation"], deterministic=True)
                following = env.step(current)["next"]
                current = env.reset_done(following)
        return current

    try:
        run(env.reset(seeds=seed), warmup)
        current = env.reset(seeds=seed)
        ids = env.simulator.episode_ids.clone()
        timer = _Timer(device); timer.start()
        run(current, steps)
        timing = timer.finish()
        completed = int((env.simulator.episode_ids - ids).sum().item())
        result = _record("policy_collection", "batched_torchrl", device, num_envs, steps, warmup,
                          friction_scale, str(dtype).removeprefix("torch."), timing,
                          completed_episodes=completed)
        result["policy"] = {"hidden_sizes": list(hidden_sizes), "mode": "deterministic_seeded_untrained_actor"}
        return result
    finally:
        env.close()


def benchmark_learning(simulator, *, device, num_envs, steps, warmup, seed,
                       friction_scale, dtype, batch_size=256, hidden_sizes=(128,128), block_steps=8):
    import torch
    from .config import SACConfig
    from .sac import SACAgent, actor_action

    settings = SACConfig(hidden_sizes=hidden_sizes, batch_size=batch_size,
                          replay_capacity=max(4096, batch_size*4, num_envs*block_steps*2))
    env = _make_env(simulator, device, num_envs, dtype, seed)
    agent = SACAgent(env.obs_size, settings, device, seed)

    def collect(current, count):
        transitions = []
        with torch.no_grad():
            for _ in range(count):
                action = actor_action(agent.actor, current["observation"], deterministic=False)
                current["action"] = action
                following = env.step(current)["next"]
                transitions.append(_transition(current, action, following))
                current = env.reset_done(following)
        if transitions:
            agent.extend(torch.stack(transitions, 0))
        return current

    def train(current, count):
        remaining = count
        while remaining > 0:
            chunk = min(block_steps, remaining)
            current = collect(current, chunk)
            agent.update()
            remaining -= chunk
        return current

    try:
        current = collect(env.reset(seeds=seed), math.ceil(batch_size/num_envs))
        current = train(current, warmup)
        current = env.reset(seeds=seed)
        ids = env.simulator.episode_ids.clone()
        old_updates = agent.gradient_updates
        timer = _Timer(device); timer.start()
        train(current, steps)
        timing = timer.finish()
        updates = agent.gradient_updates - old_updates
        completed = int((env.simulator.episode_ids - ids).sum().item())
        learning = _record("collection_and_updates", "torchrl_sac", device, num_envs, steps, warmup,
                            friction_scale, str(dtype).removeprefix("torch."), timing,
                            completed_episodes=completed, updates=updates)
        learning["sac"] = {"hidden_sizes": list(hidden_sizes), "batch_size": batch_size,
                           "block_steps": block_steps, "updates_per_block": 1,
                           "replay_capacity": settings.replay_capacity, "replay_device": str(device),
                           "prefill_transitions_excluded": math.ceil(batch_size/num_envs)*num_envs}
        # A second timing isolates optimizer/loss/replay-sampling throughput.
        for _ in range(warmup):
            agent.update()
        old_updates = agent.gradient_updates
        timer = _Timer(device); timer.start()
        for _ in range(steps):
            agent.update()
        timing = timer.finish()
        isolated = _record("sac_updates", "torchrl_sac", device, num_envs, 0, warmup,
                            friction_scale, str(dtype).removeprefix("torch."), timing,
                            updates=agent.gradient_updates-old_updates, transitions=0)
        isolated["warmup_updates_excluded"] = warmup
        isolated["warmup_steps_excluded"] = 0
        isolated["sac"] = learning["sac"]
        return [learning, isolated]
    finally:
        env.close()


@dataclass(frozen=True)
class BenchmarkOptions:
    devices: tuple[str,...] = ("cpu", "cuda")
    env_counts: tuple[int,...] = (1,128,1024,2048)
    steps: int = 100
    warmup: int = 10
    friction_scales: tuple[float,...] = (0.0,1.0)
    include_updates: bool = False
    dtype: str = "float32"
    seed: int = 7
    reference_envs: int = 1
    batch_size: int = 256
    hidden_sizes: tuple[int,...] = (128,128)
    block_steps: int = 8
    torch_threads: int = 1

    def validate(self):
        if not self.devices or any(device != "cpu" and not device.startswith("cuda") for device in self.devices):
            raise ValueError("devices must contain CPU or CUDA device names")
        for name, values, minimum in (("env_counts", self.env_counts,1),
                                       ("steps",(self.steps,),1),("warmup",(self.warmup,),0),
                                       ("seed",(self.seed,),0),("reference_envs",(self.reference_envs,),1),
                                       ("batch_size",(self.batch_size,),1),("hidden_sizes",self.hidden_sizes,1),
                                       ("block_steps",(self.block_steps,),1),("torch_threads",(self.torch_threads,),1)):
            if not values or any(isinstance(value,bool) or not isinstance(value,int) or value<minimum for value in values):
                raise ValueError(f"{name} requires integer values >= {minimum}")
        if self.reference_envs>16:
            raise ValueError("The scalar reference is limited to 16 environments; use batched CPU for larger counts")
        if not self.friction_scales or any(not math.isfinite(scale) or not 0<=scale<=1 for scale in self.friction_scales):
            raise ValueError("friction_scales must be finite fractions from zero through one")
        if self.dtype not in ("float32","float64"):
            raise ValueError("dtype must be float32 or float64")
        return self


def run_benchmarks(options: BenchmarkOptions):
    import torch
    from ..curriculum import scale_friction
    from ..physics import SimulatorConfig

    options.validate()
    target=SimulatorConfig()
    report={"schema_version":1,"kind":"research_benchmark", "created_utc":datetime.now(timezone.utc).isoformat(),
            "platform":platform.platform(),"python":platform.python_version(),
            "versions":dependency_versions(),"cuda":_cuda_report(),
            "options":{name:getattr(options,name) for name in options.__dataclass_fields__},
            "target_simulator":target.to_dict(),"records":[],"warnings":[],
            "interpretation":"Measured throughput, not learned control quality. CUDA results exist only when measured on CUDA hardware.",
            "timing_contract":"Warm-up, initialization and initial replay fill are excluded. Timers synchronize CUDA only at boundaries. Every completed environment resets so absorbing rail states cannot inflate rates.",
            "simulation_control":"4 V peak, 1 Hz deterministic sine with fixed per-environment phases and explicit initial states; sensor/delay/reset work is included.",
            "stiction_cost":"Portable CUDA uses exact fixed-bound masked event/bisection loops. Nonzero friction can be expensive; compilation is optional and disabled for this baseline."}
    dtype=getattr(torch,options.dtype)
    old_threads=torch.get_num_threads()
    torch.set_num_threads(options.torch_threads)
    try:
        for scale in options.friction_scales:
            simulator=scale_friction(target,float(scale))
            report['records'].append(benchmark_reference(simulator,steps=options.steps,warmup=options.warmup,
                                                          seed=options.seed,friction_scale=scale,num_envs=options.reference_envs))
            for requested in options.devices:
                device,reason=_resolve_requested_device(requested)
                if reason:
                    for count in options.env_counts:
                        report['records'].append({'status':'unavailable','device':requested,'num_envs':count,
                                                   'friction_scale':scale,'reason':reason})
                    if reason not in report['warnings']:report['warnings'].append(reason)
                    continue
                for count in options.env_counts:
                    arguments=dict(device=device,num_envs=count,steps=options.steps,warmup=options.warmup,
                                    seed=options.seed,friction_scale=scale,dtype=dtype)
                    phases=[("simulation",benchmark_simulation,{}),
                            ("policy_collection",benchmark_collection,{"hidden_sizes":options.hidden_sizes})]
                    if options.include_updates:
                        phases.append(("collection_and_updates",benchmark_learning,
                                       {"batch_size":options.batch_size,"hidden_sizes":options.hidden_sizes,
                                        "block_steps":options.block_steps}))
                    for phase,function,extra in phases:
                        try:
                            measured=function(simulator,**arguments,**extra)
                            report['records'].extend(measured if isinstance(measured,list) else [measured])
                        except Exception as error:
                            report['records'].append({'status':'failed','phase':phase,'device':str(device),
                                                       'num_envs':count,'friction_scale':scale,
                                                       'error':f'{type(error).__name__}: {error}'})
        requested_records=[record for record in report['records'] if record.get('backend')!='original_cpu_reference']
        measured=any(record['status']=='measured' for record in requested_records)
        failed=any(record['status']=='failed' for record in requested_records)
        unavailable=any(record['status']=='unavailable' for record in requested_records)
        report['status']='failed' if failed else 'partial' if measured and unavailable else 'complete' if measured else 'unavailable'
        return report
    finally:
        torch.set_num_threads(old_threads)


def _pipeline_smoke(device):
    import torch
    from .config import SACConfig
    from .sac import SACAgent, actor_action
    from .torchrl_env import TorchRLCartPoleEnv

    env=TorchRLCartPoleEnv(num_envs=4,device=device,episode_seconds=.02,compile_physics=False)
    agent=SACAgent(env.obs_size,SACConfig(hidden_sizes=(16,16),batch_size=8,replay_capacity=64),device,seed=7)
    initial_weights=[parameter.detach().clone() for parameter in agent.actor.parameters()]
    transitions=[]
    timer=_Timer(device);timer.start()
    try:
        current=env.reset(seeds=7)
        with torch.no_grad():
            for _ in range(4):
                action=actor_action(agent.actor,current['observation'],deterministic=False)
                current['action']=action
                following=env.step(current)['next']
                transitions.append(_transition(current,action,following))
                current=env.reset_done(following)
        agent.extend(torch.stack(transitions,0))
        losses=agent.update()
        timing=timer.finish()
        finite=all(bool(torch.isfinite(value).all().item()) for value in losses.values())
        changed=any(not torch.equal(before,after) for before,after in zip(initial_weights,agent.actor.parameters()))
        if not finite or not changed:raise RuntimeError('SAC smoke update did not produce finite losses and changed actor weights')
        sample=agent.replay.sample()
        return {'status':'passed','device':str(device),'simulation_device':str(env.simulator.state.device),
                'actor_device':str(next(agent.actor.parameters()).device),
                'replay_device':str(sample['observation'].device),
                'num_envs':4,'transitions':16,'gradient_updates':agent.gradient_updates,
                'state_shape':list(env.simulator.state.shape),'observation_shape':list(current['observation'].shape),
                'finite_losses':finite,'actor_weights_changed':changed,
                'losses':{key:float(value.cpu()) for key,value in losses.items()},
                'compile_physics':False,'control_flow':'fixed_masked_tensor_loops' if device.type=='cuda' else 'adaptive_cpu_batch_control',
                **timing}
    finally:
        env.close()


def doctor_report(*, require_cuda=False):
    versions=dependency_versions()
    missing=[name for name in CORE_PACKAGES if versions[name] is None]
    warnings=[]
    mismatched={name:{'tested':expected,'installed':versions.get(name)} for name,expected in TESTED_CORE.items()
                if versions.get(name) is not None and versions[name].split('+')[0]!=expected}
    if mismatched:warnings.append('Some core versions differ from the tested lock; the runtime smoke test is still required.')
    missing_gui=[name for name in ('PySide6','pyqtgraph') if versions[name] is None]
    if missing_gui:warnings.append('Desktop viewer dependencies missing: '+', '.join(missing_gui))
    report={'schema_version':1,'kind':'research_doctor','created_utc':datetime.now(timezone.utc).isoformat(),
            'platform':platform.platform(),'python':platform.python_version(),'versions':versions,
            'tested_core':TESTED_CORE,'version_differences':mismatched,'missing_core_dependencies':missing,
            'require_cuda':bool(require_cuda),'warnings':warnings,
            'cuda':{'available':False,'pytorch_cuda_runtime':None,'devices':[]},
            'smoke':{'status':'not_run'},
            'note':'A smoke pass checks local simulation, actor inference, replay and one SAC update; it does not establish swing-up learning or GPU speedup. Native ordinary CUDA does not require torch.compile or a standalone CUDA Toolkit.'}
    if missing:
        report.update(status='missing_dependencies')
        report['smoke']['reason']='Install the missing core dependencies before running the pipeline.'
        return report
    import torch

    report['cuda']=_cuda_report()
    if not report['cuda']['available']:
        warnings.append('CUDA hardware/runtime unavailable; no CUDA execution or performance claim is made.')
        if require_cuda:
            report['status']='cuda_unavailable'
            report['smoke']['reason']='CUDA was required; CPU was not substituted.'
            return report
    device=torch.device('cuda',torch.cuda.current_device()) if require_cuda else torch.device('cpu')
    old_threads=torch.get_num_threads();torch.set_num_threads(1)
    try:
        report['smoke']=_pipeline_smoke(device)
        report['status']='passed'
    except Exception as error:
        report['status']='failed'
        report['smoke']={'status':'failed','device':str(device),'error':f'{type(error).__name__}: {error}'}
    finally:
        torch.set_num_threads(old_threads)
    return report


def benchmark_main(argv=None):
    parser=argparse.ArgumentParser(description='Measure reference CPU, batched tensor simulation, actor collection and optional SAC update throughput.')
    parser.add_argument('--devices',nargs='+',default=['cpu','cuda'])
    parser.add_argument('--env-counts',nargs='+',type=int,default=[1,128,1024,2048])
    parser.add_argument('--steps',type=int,default=100)
    parser.add_argument('--warmup',type=int,default=10)
    parser.add_argument('--friction-scales',nargs='+',type=float,default=[0.,1.])
    parser.add_argument('--output',type=Path,default=Path('results/research_benchmark.json'))
    parser.add_argument('--include-updates',action='store_true')
    parser.add_argument('--dtype',choices=['float32','float64'],default='float32')
    parser.add_argument('--seed',type=int,default=7)
    parser.add_argument('--reference-envs',type=int,default=1)
    parser.add_argument('--batch-size',type=int,default=256)
    parser.add_argument('--block-steps',type=int,default=8)
    parser.add_argument('--torch-threads',type=int,default=1)
    args=parser.parse_args(argv)
    options=BenchmarkOptions(devices=tuple(args.devices),env_counts=tuple(args.env_counts),steps=args.steps,
                              warmup=args.warmup,friction_scales=tuple(args.friction_scales),
                              include_updates=args.include_updates,dtype=args.dtype,seed=args.seed,
                              reference_envs=args.reference_envs,batch_size=args.batch_size,
                              block_steps=args.block_steps,torch_threads=args.torch_threads)
    try:
        report=run_benchmarks(options)
    except (ImportError,ValueError) as error:
        parser.error(str(error))
    _write_json(args.output,report)
    for record in report['records']:
        if record['status']=='measured':
            speed=record.get('transitions_per_second')
            throughput=f'{speed:,.0f} transitions/s' if speed is not None else f"{record['updates_per_second']:,.1f} updates/s"
            print(f"{record['device']:7s} {record['phase']:23s} N={record['num_envs']:5d} friction={record['friction_scale']:.0%}: {throughput}")
        else:
            print(f"{record['device']}: {record['status']} - {record.get('reason',record.get('error',''))}")
    print(f'Saved benchmark: {args.output}')
    return 1 if report['status']=='failed' else 2 if report['status']=='unavailable' else 0


def doctor_main(argv=None):
    parser=argparse.ArgumentParser(description='Check the open-source research stack and run a real simulator/actor/SAC smoke update.')
    parser.add_argument('--require-cuda',action='store_true',help='Require and actually test CUDA; never substitute CPU')
    parser.add_argument('--output',type=Path,help='Optional machine-readable JSON report')
    args=parser.parse_args(argv)
    report=doctor_report(require_cuda=args.require_cuda)
    if args.output:_write_json(args.output,report)
    print(json.dumps(report,indent=2,allow_nan=False))
    return 0 if report['status']=='passed' else 2 if report['status']=='cuda_unavailable' else 1
