"""Nonblocking, standard-library subprocess jobs for the desktop GUI.

The GUI thread only starts jobs, requests cancellation, and drains events.
Output is read on worker threads; no Tk widget is accessed here. Commands use
the current Python interpreter, an argument list, and ``shell=False``.
"""

from __future__ import annotations

import atexit
from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from typing import Sequence
import uuid


@dataclass(frozen=True)
class JobEvent:
    """A console/lifecycle event. ``kind`` is output, started, status, or finished."""

    kind: str
    text: str
    returncode: int | None = None
    job_id: str = ""


class JobManager:
    """Run at most one owned Python job, with a bounded console backlog.

    ``start(kind, args, stop_file=None)`` takes a script plus its arguments;
    ``sys.executable -u`` is prepended. For ``kind='train'``, a unique stop file
    is created in .gui_jobs when omitted, and --stop-file is appended when
    absent. A caller-supplied stop file must be dedicated to this job.

    ``stop()`` cooperatively stops training so its final checkpoint is saved.
    Other jobs receive process-group termination. ``force_stop()`` explicitly
    discards that saving opportunity. ``shutdown()`` is nonblocking, first
    requesting a normal stop and then enforcing bounded process cleanup.
    """

    def __init__(self, project_root: str | Path, max_events: int = 2000):
        self.project_root = Path(project_root).expanduser().resolve()
        if not self.project_root.is_dir():
            raise ValueError("project_root must be an existing directory")
        if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 1:
            raise ValueError("max_events must be a positive integer")
        self._lock = threading.RLock()
        self._lines = deque(maxlen=max_events)
        self._lifecycle = deque(maxlen=32)
        self._sequence = 0
        self._dropped_lines = 0
        self._process: subprocess.Popen | None = None
        self._kind: str | None = None
        self._job_id = ""
        self._status = "idle"
        self._returncode: int | None = None
        self._stop_file: Path | None = None
        self._stop_requested = False
        self._closed = False
        self._shutdown_started = False
        atexit.register(self._at_exit)

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._process is not None and self._returncode is None

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def kind(self) -> str | None:
        with self._lock:
            return self._kind

    @property
    def returncode(self) -> int | None:
        with self._lock:
            return self._returncode

    @property
    def job_id(self) -> str:
        with self._lock:
            return self._job_id

    @property
    def stop_file(self) -> Path | None:
        with self._lock:
            return self._stop_file

    def _emit(self, event: JobEvent) -> None:
        with self._lock:
            entry = (self._sequence, event)
            self._sequence += 1
            if event.kind == "output":
                if len(self._lines) == self._lines.maxlen:
                    self._dropped_lines += 1
                self._lines.append(entry)
            else:
                # Console floods cannot evict lifecycle/completion events.
                self._lifecycle.append(entry)

    def drain_events(self, max_events: int = 200) -> list[JobEvent]:
        """Return queued events without waiting; call this from Tk's after()."""
        if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 1:
            raise ValueError("max_events must be a positive integer")
        result = []
        with self._lock:
            if self._dropped_lines:
                result.append(JobEvent("output", f"[console] {self._dropped_lines} older lines omitted.",
                                       job_id=self._job_id))
                self._dropped_lines = 0
            while len(result) < max_events and (self._lines or self._lifecycle):
                if not self._lines:
                    source = self._lifecycle
                elif not self._lifecycle:
                    source = self._lines
                else:
                    source = self._lines if self._lines[0][0] < self._lifecycle[0][0] else self._lifecycle
                result.append(source.popleft()[1])
        return result

    def _path(self, value: str | Path) -> Path:
        path = Path(value).expanduser()
        return path.absolute() if path.is_absolute() else (self.project_root / path).absolute()

    def start(self, kind: str, args: Sequence[str | Path],
              stop_file: str | Path | None = None) -> str:
        """Start a Python command and return its unique job ID.

        Raises RuntimeError if a job is already running or shutdown has begun.
        Spawn failures are raised to the caller and also appear in the console.
        """
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("kind must be a nonempty string")
        if isinstance(args, (str, bytes)) or not args:
            raise ValueError("args must be a nonempty argument sequence, not a shell string")
        arguments = [os.fspath(value) for value in args]
        with self._lock:
            if self._closed:
                raise RuntimeError("This job manager has been shut down")
            if self.is_running:
                raise RuntimeError("A job is already running; stop or wait for it first")
            job_id = uuid.uuid4().hex
            selected_stop = self._path(stop_file) if stop_file is not None else None
            if kind == "train":
                if "--stop-file" in arguments:
                    index = arguments.index("--stop-file")
                    if index + 1 >= len(arguments):
                        raise ValueError("--stop-file needs a path")
                    supplied_stop = self._path(arguments[index + 1])
                    if selected_stop is not None and supplied_stop != selected_stop:
                        raise ValueError("stop_file differs from the command's --stop-file")
                    selected_stop = supplied_stop
                    arguments[index + 1] = str(selected_stop)
                else:
                    selected_stop = selected_stop or (self.project_root / ".gui_jobs" / f"{job_id}.stop")
                    arguments += ["--stop-file", str(selected_stop)]
            if selected_stop is not None:
                if selected_stop.is_symlink() or selected_stop.is_dir():
                    raise ValueError("The stop file must be a dedicated ordinary file path")
                selected_stop.parent.mkdir(parents=True, exist_ok=True)
                selected_stop.unlink(missing_ok=True)
            command = [sys.executable, "-u", *arguments]
            environment = os.environ.copy()
            environment["PYTHONUNBUFFERED"] = "1"
            environment["PYTHONIOENCODING"] = "utf-8"
            options = {"start_new_session": True} if os.name != "nt" else {
                "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP,
            }
            self._job_id, self._kind = job_id, kind
            self._returncode = None
            self._stop_file = selected_stop
            self._stop_requested = False
            try:
                process = subprocess.Popen(
                    command, cwd=str(self.project_root), env=environment, shell=False,
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", bufsize=1, **options,
                )
            except OSError as error:
                self._process = None
                self._status = "failed"
                self._emit(JobEvent("status", f"Could not start {kind}: {error}", job_id=job_id))
                raise
            self._process = process
            self._status = "running"
            self._emit(JobEvent("started", f"Started {kind} (PID {process.pid}).", job_id=job_id))
            reader = threading.Thread(target=self._read_output, args=(process, job_id),
                                      name=f"job-output-{job_id[:8]}", daemon=True)
            reader.start()
            threading.Thread(target=self._watch, args=(process, reader, job_id),
                             name=f"job-watch-{job_id[:8]}", daemon=True).start()
            return job_id

    def _read_output(self, process: subprocess.Popen, job_id: str) -> None:
        assert process.stdout is not None
        try:
            while True:
                # Bound unusually long/non-newline output as well as line count.
                text = process.stdout.readline(16384)
                if not text:
                    break
                self._emit(JobEvent("output", text.rstrip("\r\n"), job_id=job_id))
        except (OSError, ValueError) as error:
            if process.poll() is None:
                self._emit(JobEvent("status", f"Console reader stopped: {error}", job_id=job_id))
        finally:
            process.stdout.close()

    def _watch(self, process: subprocess.Popen, reader: threading.Thread, job_id: str) -> None:
        code = process.wait()
        if os.name != "nt":
            # Background descendants are part of this job even if they redirect
            # stdout. The job's isolated group must not survive its script.
            self._signal_process(process, force=False, include_exited_group=True)
        reader.join(timeout=1.0)
        if os.name != "nt":
            self._signal_process(process, force=True, include_exited_group=True)
            if reader.is_alive():
                reader.join(timeout=0.5)
        with self._lock:
            if self._job_id != job_id:
                return
            self._returncode = int(code)
            self._status = "stopped" if self._stop_requested else ("finished" if code == 0 else "failed")
            self._emit(JobEvent("finished", f"{self._kind} {self._status} (exit {code}).", int(code), job_id))

    @staticmethod
    def _signal_process(process: subprocess.Popen, force: bool,
                        include_exited_group: bool = False) -> None:
        if process.poll() is not None and not include_exited_group:
            return
        try:
            if os.name == "nt":
                # Windows' taskkill targets this exact owned PID and its tree;
                # no image-name or global process matching is used.
                command = ["taskkill", "/PID", str(process.pid), "/T"]
                if force:
                    command.append("/F")
                completed = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                           stderr=subprocess.DEVNULL, timeout=2.0, check=False, shell=False)
                if completed.returncode and process.poll() is None:
                    process.kill() if force else process.terminate()
            else:
                os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        except (OSError, subprocess.TimeoutExpired):
            if process.poll() is None:
                process.kill() if force else process.terminate()

    def _terminate_and_wait(self, process: subprocess.Popen, force: bool = False) -> None:
        self._signal_process(process, force=force)
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self._signal_process(process, force=True)
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._emit(JobEvent("status", "The owned subprocess has not exited after forced termination.",
                                    job_id=self._job_id))

    def stop(self) -> bool:
        """Request a graceful training stop, or terminate another owned job."""
        with self._lock:
            if not self.is_running:
                return False
            if self._stop_requested:
                return True
            process, job_id = self._process, self._job_id
            if self._kind == "train" and self._stop_file is not None:
                self._stop_file.touch()
                text = "Stop requested; training will save its final checkpoint."
            else:
                text = "Stopping the owned subprocess."
                threading.Thread(target=self._terminate_and_wait, args=(process,),
                                 name=f"job-stop-{job_id[:8]}", daemon=False).start()
            self._stop_requested = True
            self._status = "stopping"
            self._emit(JobEvent("status", text, job_id=job_id))
            return True

    def force_stop(self) -> bool:
        """Explicitly force termination; an in-progress checkpoint may be lost."""
        with self._lock:
            if not self.is_running:
                return False
            process, job_id = self._process, self._job_id
            self._stop_requested = True
            self._status = "stopping"
            self._emit(JobEvent("status", "Force-stopping the owned subprocess; saving is not guaranteed.",
                                job_id=job_id))
            threading.Thread(target=self._terminate_and_wait, args=(process, True),
                             name=f"job-kill-{job_id[:8]}", daemon=False).start()
            return True

    def shutdown(self, grace_seconds: float = 10.0) -> None:
        """Begin bounded cleanup and return immediately; further starts fail."""
        if not 0 <= grace_seconds <= 60:
            raise ValueError("grace_seconds must lie between 0 and 60")
        with self._lock:
            self._closed = True
            if self._shutdown_started or not self.is_running:
                return
            self._shutdown_started = True
            process = self._process
            self.stop()

        def cleanup():
            try:
                process.wait(timeout=grace_seconds)
            except subprocess.TimeoutExpired:
                self._terminate_and_wait(process)

        # A non-daemon cleanup worker keeps interpreter shutdown alive just
        # long enough to reap the owned child, without blocking the Tk thread.
        threading.Thread(target=cleanup, name="job-shutdown", daemon=False).start()

    def _at_exit(self) -> None:
        """Last-resort cleanup if the caller omitted normal GUI shutdown."""
        with self._lock:
            process = self._process
            pending = process is not None and self._returncode is None
        if pending:
            if os.name != "nt":
                # The leader may just have exited while its watcher is still
                # draining output. Only a currently pending owned group is
                # eligible; never signal a historical completed job's PID.
                self._signal_process(process, force=True, include_exited_group=True)
            if process.poll() is None:
                self._terminate_and_wait(process, force=True)
