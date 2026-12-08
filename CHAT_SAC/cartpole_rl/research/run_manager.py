"""Process-aware learner admission and discovery, shared by GUI and CLI.

The global lock protects admission; a second OS lock remains held for each
learner's lifetime. Crashes release OS locks automatically. A PID alone never
proves ownership, and stop requests are cooperative files, never OS signals.
This module imports neither Torch nor Qt.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import errno
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import time
import uuid

from .atomic_io import write_json_atomic, write_text_atomic


DEFAULT_RUN_ROOT = Path(__file__).resolve().parents[2] / "runs"
ACTIVE_STATUSES = {"initializing", "training", "running", "final_evaluation"}


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _read(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, UnicodeError):
        return {}


@lru_cache(maxsize=1)
def _linux_boot():
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    epoch = next(int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                 if line.startswith("btime "))
    return boot, epoch


def process_identity(pid):
    """Return liveness and an OS creation identity, including zombie handling."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return {"state": "missing", "birth": None, "started_epoch": None}
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.GetProcessTimes.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4)]
        kernel.GetProcessTimes.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x1000 | 0x00100000, False, pid)
        if not handle:
            code = ctypes.get_last_error()
            return {"state": "missing" if code in (87, 1168) else "unknown",
                    "birth": None, "started_epoch": None}
        try:
            if kernel.WaitForSingleObject(handle, 0) == 0:
                return {"state": "missing", "birth": None, "started_epoch": None}
            creation, exit_time, kernel_time, user_time = (wintypes.FILETIME() for _ in range(4))
            if not kernel.GetProcessTimes(handle, *(ctypes.byref(v) for v in
                    (creation, exit_time, kernel_time, user_time))):
                return {"state": "unknown", "birth": None, "started_epoch": None}
            ticks = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
            return {"state": "alive", "birth": f"windows:{ticks}",
                    "started_epoch": ticks / 10_000_000 - 11_644_473_600}
        finally:
            kernel.CloseHandle(handle)
    if Path("/proc").is_dir():
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
            fields = stat[stat.rfind(")") + 2:].split()
            if fields[0] in ("Z", "X"):
                return {"state": "missing", "birth": None, "started_epoch": None}
            start = int(fields[19])
            boot, boot_time = _linux_boot()
            return {"state": "alive", "birth": f"linux:{boot}:{start}",
                    "started_epoch": boot_time + start / os.sysconf("SC_CLK_TCK")}
        except FileNotFoundError:
            return {"state": "missing", "birth": None, "started_epoch": None}
        except (OSError, ValueError, IndexError, StopIteration):
            return {"state": "unknown", "birth": None, "started_epoch": None}
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        state = "missing"
    except PermissionError:
        state = "unknown"
    else:
        state = "alive"
    return {"state": state, "birth": None, "started_epoch": None}


class _Busy(RuntimeError):
    pass


class _FileLock:
    def __init__(self, path):
        self.path = Path(path)
        self.file = None

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a+b")
        try:
            if self.path.stat().st_size == 0:
                self.file.write(b"0"); self.file.flush()
            self.file.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.file.close(); self.file = None
            if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise _Busy(str(self.path)) from error
            raise
        return self

    def close(self):
        if self.file is not None:
            try:
                self.file.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)
            finally:
                self.file.close(); self.file = None


def _is_locked(path):
    if not Path(path).is_file():
        return False
    lock = _FileLock(path)
    try:
        lock.acquire()
    except _Busy:
        return True
    except OSError:
        return None
    else:
        lock.close()
        return False


def _matches(pid, birth):
    identity = process_identity(pid)
    return (identity["state"] == "alive" and birth is not None and identity["birth"] == birth)


class RunConflict(RuntimeError):
    def __init__(self, runs):
        self.runs = list(runs)
        details = "; ".join(f"{str(row.get('algorithm', '?')).upper()} · {row['run_dir']} · PID {row.get('pid') or '?'}"
                            for row in self.runs[:3])
        super().__init__("A learner is already active or starting. Attach to it, request Stop and wait for its "
                         "checkpoint, or explicitly allow a parallel learner. " + details)


class RunRegistry:
    def __init__(self, root=None, *, reservation_seconds=120.0):
        self.root = Path(root or DEFAULT_RUN_ROOT).expanduser().resolve()
        self.directory = self.root / ".research_run_manager"
        self.entries = self.directory / "entries"
        self.reservation_seconds = float(reservation_seconds)
        if not 1 <= self.reservation_seconds <= 3600:
            raise ValueError("Reservation duration must be between 1 and 3600 seconds")

    @contextmanager
    def _guard(self):
        lock = _FileLock(self.directory / "admission.lock")
        deadline = time.monotonic() + 3.0
        while True:
            try:
                lock.acquire(); break
            except _Busy:
                if time.monotonic() >= deadline:
                    raise RuntimeError("Run manager is busy; retry the operation")
                time.sleep(.01)
        try:
            yield
        finally:
            lock.close()

    def _entry_path(self, token):
        if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", token):
            raise ValueError("Invalid run-manager entry identifier")
        return self.entries / f"{token}.json"

    def _lease_path(self, token):
        self._entry_path(token)
        return self.directory / "leases" / f"{token}.lock"

    def _write(self, record):
        write_json_atomic(self._entry_path(record["entry_id"]), record)

    @staticmethod
    def _observed_id(run_dir):
        return "observed_" + hashlib.sha256(os.fsencode(run_dir)).hexdigest()[:24]

    def remember_run(self, run_dir):
        path = Path(run_dir).expanduser().resolve()
        record = {"schema_version": 1, "entry_id": self._observed_id(path),
                  "phase": "observed", "run_dir": str(path), "created_utc": _utc()}
        with self._guard():
            self._write(record)

    def _paths_and_records(self):
        records = []
        if self.entries.is_dir():
            for path in self.entries.glob("*.json"):
                value = _read(path)
                if (value.get("schema_version") == 1 and value.get("entry_id") == path.stem
                        and isinstance(value.get("run_dir"), str)):
                    records.append(value)
        paths = {Path(record["run_dir"]).resolve() for record in records}
        if self.root.is_dir():
            # Run roots are intentionally shallow; never walk model/replay trees.
            for path in self.root.iterdir():
                if path.is_dir() and path != self.directory and any((path / name).is_file()
                        for name in ("status.json", "metadata.json", "LEARNER_LOCK.json")):
                    paths.add(path.resolve())
        return paths, records

    def _row(self, record, now, details=True):
        run = Path(record["run_dir"])
        # Ownership (active/uncertain/blocks_start/can_stop) never depends on
        # these files; without details only the progress/status columns stay empty.
        status = _read(run / "status.json") if details else {}
        metadata = _read(run / "metadata.json") if details else {}
        row = {**record, "algorithm": status.get("algorithm", metadata.get("algorithm", record.get("algorithm", "unknown"))),
               "transitions": status.get("transitions", metadata.get("final_transitions", 0)),
               "simulated_seconds_per_env": status.get("simulated_seconds_per_env"),
               "run_status": str(status.get("status", metadata.get("status", record.get("status",
                                 "initializing" if record.get("phase") == "active" else "unknown")))),
               "started_utc": metadata.get("started_utc", record.get("created_utc")),
               "active": False, "uncertain": False, "can_stop": False,
               "log_path": str(run / "learner.log")}
        phase = record.get("phase")
        if phase == "reserved":
            child = record.get("child_pid")
            live = (_matches(child, record.get("child_birth")) if child else
                    _matches(record.get("owner_pid"), record.get("owner_birth")))
            row["pid"] = child
            row["active"] = live and now < record.get("expires_epoch", 0)
            row["uncertain"] = (bool(child) and record.get("child_birth") is None
                and process_identity(child)["state"] != "missing" and now < record.get("expires_epoch", 0))
            row["manager_status"] = (("Stop requested during startup" if record.get("stop_requested_utc") else "Starting")
                                     if row["active"] else "Unverified launch process"
                                     if row["uncertain"] else "Launch expired or exited")
            row["can_stop"] = row["active"]
        elif phase == "active":
            locked = _is_locked(self._lease_path(record["entry_id"]))
            matches = _matches(record.get("pid"), record.get("process_birth"))
            row["active"] = locked is True and matches
            row["uncertain"] = locked is None or (locked is True and not matches)
            row["can_stop"] = row["active"]
            row["manager_status"] = ("Stopping / saving checkpoint" if record.get("stop_requested_utc") else
                                     row["run_status"].replace("_", " ").capitalize()) if row["active"] else (
                                         "Process ownership unavailable" if row["uncertain"] else "Process exited")
        elif phase == "released":
            row["manager_status"] = ("Process exited" if row["run_status"] in ACTIVE_STATUSES or row["run_status"] == "unknown"
                                     else row["run_status"].replace("_", " ").capitalize())
        elif phase == "cancelled":
            row["manager_status"] = "Launch cancelled"
        else:
            row["manager_status"] = ("No active process" if row["run_status"] in ACTIVE_STATUSES else
                                     str(row["run_status"]).replace("_", " ").capitalize())
        row["blocks_start"] = row["active"] or row["uncertain"]
        return row

    def _legacy_row(self, run, current):
        lock = _read(run / "LEARNER_LOCK.json")
        if not lock:
            return current
        pid = lock.get("pid")
        identity = process_identity(pid)
        try:
            created = datetime.fromisoformat(lock["created_utc"]).timestamp()
        except (ValueError, TypeError, KeyError):
            created = None
        # A later process creation proves PID reuse. A live process whose
        # creation predates its lock is the still-running legacy learner.
        known = identity["state"] == "alive" and identity["birth"] is not None and created is not None
        live = known and identity["started_epoch"] <= created + 1.0
        uncertain = identity["state"] == "unknown" or (identity["state"] == "alive" and not known)
        if not live and not uncertain:
            return current
        return {**current, "phase": "legacy", "pid": pid, "process_birth": identity["birth"],
                "legacy_lock_token": lock.get("token"), "active": live, "uncertain": uncertain,
                "can_stop": live, "blocks_start": True, "stop_file": str(run / "STOP"),
                "manager_status": "Active legacy learner" if live else "Unverified legacy process"}

    def list_runs(self, *, details=True):
        """One row per known run, learners that block a start first.

        ``details=False`` skips reading every run's status/metadata files: the
        ownership fields (``active``, ``uncertain``, ``blocks_start``,
        ``can_stop``, ``pid``) are identical, progress columns are not filled.
        """
        paths, records = self._paths_and_records()
        now = time.time()
        chosen = {}
        resolved = {}
        for record in records:
            row = self._row(record, now, details)
            name = row["run_dir"]
            if name not in resolved:
                resolved[name] = str(Path(name).resolve())
            key = resolved[name]
            previous = chosen.get(key)
            if previous is None or (row["blocks_start"], record.get("created_utc", "")) > (
                    previous["blocks_start"], previous.get("created_utc", "")):
                chosen[key] = row
        for run in paths:
            key = str(run)
            row = chosen.get(key) or self._row({"entry_id": self._observed_id(run),
                "run_dir": key, "phase": "observed"}, now, details)
            if not row["blocks_start"]:
                row = self._legacy_row(run, row)
            chosen[key] = row
        return sorted(chosen.values(), key=lambda row: (not row["blocks_start"], row["run_dir"]))

    def active_runs(self):
        return [row for row in self.list_runs(details=False) if row["blocks_start"]]

    def forget_missing_runs(self):
        """Delete registry entries whose run folder no longer exists; returns how many.

        Deleted runs and the temporary folders of tests or benchmarks otherwise
        stay listed for ever and slow every refresh. An entry of a learner that
        is, or may be, still running is kept, and run folders are never touched.
        """
        if not self.entries.is_dir():
            return 0
        removed = 0
        with self._guard():
            now = time.time()
            for path in self.entries.glob("*.json"):
                record = _read(path)
                run_dir = record.get("run_dir")
                if not isinstance(run_dir, str) or not run_dir or record.get("entry_id") != path.stem:
                    continue  # unreadable or foreign: leave it alone
                if Path(run_dir).is_dir() or self._row(record, now, details=False)["blocks_start"]:
                    continue
                path.unlink(missing_ok=True)
                lease = self.directory / "leases" / f"{path.stem}.lock"
                if _is_locked(lease) is False:
                    lease.unlink(missing_ok=True)
                removed += 1
        return removed

    def _check_admission(self, run, allow_parallel, *, excluding=None):
        active = [row for row in self.active_runs() if row["entry_id"] != excluding]
        conflicts = [row for row in active if row["run_dir"] == str(run) or not allow_parallel]
        if conflicts:
            raise RunConflict(conflicts)

    def reserve_launch(self, run_dir, algorithm, *, stop_file=None, allow_parallel=False):
        if not isinstance(allow_parallel, bool):
            raise ValueError("allow_parallel must be boolean")
        run = Path(run_dir).expanduser().resolve()
        identity = process_identity(os.getpid())
        if identity["birth"] is None:
            raise RuntimeError("Cannot establish the launcher's process creation identity")
        with self._guard():
            self._check_admission(run, allow_parallel)
            token = uuid.uuid4().hex
            self._write({"schema_version": 1, "entry_id": token, "phase": "reserved",
                "run_dir": str(run), "algorithm": str(algorithm), "created_utc": _utc(),
                "expires_epoch": time.time() + self.reservation_seconds,
                "owner_pid": os.getpid(), "owner_birth": identity["birth"],
                "stop_file": str(Path(stop_file or run / "STOP").expanduser().resolve()),
                "allow_parallel": bool(allow_parallel)})
            return token

    def bind_launch(self, token, pid):
        identity = process_identity(pid)
        with self._guard():
            record = _read(self._entry_path(token))
            if record.get("phase") in ("active", "released") and record.get("pid") == pid:
                return
            if record.get("phase") != "reserved":
                raise ValueError("The launch reservation is no longer available")
            record.update(child_pid=pid, child_birth=identity["birth"])
            self._write(record)

    def cancel_launch(self, token):
        with self._guard():
            record = _read(self._entry_path(token))
            if record.get("phase") == "reserved":
                record.update(phase="cancelled", finished_utc=_utc())
                self._write(record)

    def acquire_learner(self, run_dir, algorithm, *, stop_file=None,
                        reservation_token=None, allow_parallel=False):
        if not isinstance(allow_parallel, bool):
            raise ValueError("allow_parallel must be boolean")
        run = Path(run_dir).expanduser().resolve()
        stop = Path(stop_file or run / "STOP").expanduser().resolve()
        identity = process_identity(os.getpid())
        if identity["birth"] is None:
            raise RuntimeError("Cannot establish learner process creation identity")
        with self._guard():
            record = {}
            token = reservation_token or uuid.uuid4().hex
            if reservation_token:
                record = _read(self._entry_path(token))
                if (record.get("phase") != "reserved" or record.get("run_dir") != str(run)
                        or record.get("stop_file") != str(stop) or record.get("allow_parallel") != bool(allow_parallel)
                        or time.time() >= record.get("expires_epoch", 0)):
                    raise ValueError("Launch reservation expired, changed or belongs to another run")
                child_pid = record.get("child_pid")
                # On Windows sys.executable may be a launcher stub (venv redirector, py.exe,
                # conda/Store shim) that re-spawns the real interpreter, so the PID bound by
                # the GUI can be this process's direct parent rather than this process.
                via_launcher = (child_pid is not None and child_pid != os.getpid()
                                and child_pid == os.getppid()
                                and _matches(child_pid, record.get("child_birth")))
                if child_pid not in (None, os.getpid()) and not via_launcher:
                    raise ValueError("Launch reservation belongs to another child process")
                if child_pid is None and not _matches(record.get("owner_pid"), record.get("owner_birth")):
                    raise ValueError("The launch reservation's owner exited before handing off the child")
                if (not via_launcher and record.get("child_birth") is not None
                        and record["child_birth"] != identity["birth"]):
                    raise ValueError("The reserved child process identity changed")
            self._check_admission(run, allow_parallel, excluding=reservation_token)
            lock = _FileLock(self._lease_path(token)).acquire()
            try:
                record.update(schema_version=1, entry_id=token, phase="active", run_dir=str(run),
                              algorithm=str(algorithm), pid=os.getpid(), process_birth=identity["birth"],
                              created_utc=record.get("created_utc", _utc()), acquired_utc=_utc(),
                              stop_file=str(stop), allow_parallel=bool(allow_parallel))
                self._write(record)
            except BaseException:
                lock.close(); raise
            return RunLease(self, token, lock)

    def rename_run(self, run_dir, new_name):
        """Rename a run folder in place and keep its registry entries pointing at it.

        Refused while any learner uses (or may use) the run. Admission is held,
        so no learner can start in either folder during the rename.
        """
        from .run_retention import validate_run_name
        old = Path(run_dir).expanduser().resolve()
        new = old.with_name(validate_run_name(new_name))
        if new == old:
            return old
        with self._guard():
            if not old.is_dir():
                raise FileNotFoundError(f"Run folder not found: {old}")
            busy = [row for row in self.list_runs()
                    if row["blocks_start"] and Path(row["run_dir"]).resolve() in (old, new)]
            if busy:
                raise ValueError("A learner is using this run; stop it before renaming the folder")
            if new.exists():
                raise FileExistsError(f"A folder named '{new.name}' already exists")
            try:
                os.rename(old, new)
            except PermissionError as error:
                raise PermissionError(
                    f"Windows reports '{old.name}' is in use (attached in a viewer, open in Explorer, "
                    f"TensorBoard or an evaluator). Close it and retry. ({error})") from error
            if self.entries.is_dir():
                for path in self.entries.glob("*.json"):
                    record = _read(path)
                    if record.get("run_dir") != str(old):
                        continue
                    if record.get("entry_id", "").startswith("observed_"):
                        path.unlink(missing_ok=True)
                        record["entry_id"] = self._observed_id(new)
                    record["run_dir"] = str(new)
                    self._write(record)
        return new

    def request_stop(self, entry_id):
        with self._guard():
            row = next((row for row in self.list_runs() if row["entry_id"] == entry_id), None)
            if row is None or not row["can_stop"]:
                raise ValueError("That learner is no longer a verified active process; refresh the run manager")
            stop = Path(row["stop_file"])
            if row["phase"] != "legacy":
                record = _read(self._entry_path(entry_id))
                record["stop_requested_utc"] = _utc()
                self._write(record)
            write_text_atomic(stop, f"Stop requested for managed learner {entry_id} at {_utc()}.\n")
            return str(stop)


class RunLease:
    def __init__(self, registry, token, lock):
        self.registry, self.token, self.lock = registry, token, lock
        self.closed = False

    @property
    def stop_requested(self):
        """Distinguish this launch's stop from a stale STOP on resume."""
        return bool(_read(self.registry._entry_path(self.token)).get("stop_requested_utc"))

    def clear_stale_stop(self, path):
        """Clear only an earlier launch's STOP, serialized with new requests."""
        if self.closed:
            return False
        target = Path(path).expanduser().resolve()
        with self.registry._guard():
            record = _read(self.registry._entry_path(self.token))
            if record.get("phase") != "active" or record.get("pid") != os.getpid():
                raise RuntimeError("Cannot clear STOP without an active learner lease")
            if target != Path(record["stop_file"]):
                raise ValueError("STOP path differs from this learner's registered stop file")
            if record.get("stop_requested_utc"):
                return False
            target.unlink(missing_ok=True)
            return True

    def update(self, **values):
        if self.closed:
            return
        permitted = {"run_id", "status", "transitions"}
        if set(values) - permitted:
            raise ValueError("Unsupported run-manager progress fields")
        try:
            with self.registry._guard():
                record = _read(self.registry._entry_path(self.token))
                record.update(values)
                self.registry._write(record)
        except (OSError, RuntimeError):
            # Status files already contain progress. A transient manager
            # refresh must not interrupt optimization or checkpoint saving.
            return False
        return True

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            with self.registry._guard():
                record = _read(self.registry._entry_path(self.token))
                if record.get("phase") == "active" and record.get("pid") == os.getpid():
                    record.update(phase="released", finished_utc=_utc())
                    self.registry._write(record)
        except (OSError, RuntimeError):
            # The OS lock is authoritative and always released below. Readers
            # correctly classify an old active record as exited afterward.
            pass
        finally:
            self.lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


__all__ = ["DEFAULT_RUN_ROOT", "RunRegistry", "RunLease", "RunConflict", "process_identity"]
