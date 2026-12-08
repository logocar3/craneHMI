"""Atomic file publication with bounded retries for Windows sharing conflicts.

This module deliberately imports only the standard library. The destination is
never deleted as a fallback: readers retain either the preceding complete file
or the new complete file. Required publications still raise if retries expire.
"""
from __future__ import annotations

import errno
import json
import math
import os
from pathlib import Path
import time
import uuid


def is_windows_replace_contention(error):
    """Recognize actual Windows error codes, not all PermissionError instances."""
    return isinstance(error, OSError) and getattr(error, "winerror", None) in (5, 32, 33)


class AtomicReplaceBlocked(PermissionError):
    """A Windows replacement remained blocked for the bounded retry interval."""
    def __init__(self, source, destination, last_error, attempts, elapsed):
        code = getattr(last_error, "winerror", None)
        message = (f"Atomic replacement blocked by Windows error {code} after "
                   f"{attempts} attempts in {elapsed:.3f}s: {last_error.strerror or last_error}")
        super().__init__(last_error.errno or errno.EACCES, message, os.fspath(source))
        self.filename2 = os.fspath(destination)
        self.winerror = code
        self.source, self.destination = Path(source), Path(destination)
        self.last_error, self.attempts, self.elapsed = last_error, attempts, elapsed


def replace_file(source, destination, *, retry_timeout=2.0):
    if isinstance(retry_timeout, bool) or not isinstance(retry_timeout, (int, float)):
        raise ValueError("retry_timeout must be a finite nonnegative number")
    if not math.isfinite(retry_timeout) or retry_timeout < 0:
        raise ValueError("retry_timeout must be a finite nonnegative number")
    started = time.monotonic()
    deadline = started + retry_timeout
    delay, attempts = .01, 0
    while True:
        attempts += 1
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            if not is_windows_replace_contention(error):
                raise
            now = time.monotonic()
            remaining = deadline - now
            if remaining <= 0:
                raise AtomicReplaceBlocked(source, destination, error, attempts, now - started) from error
            time.sleep(min(delay, remaining))
            delay = min(.1, delay * 2)


def temporary_sibling(path, suffix=".tmp"):
    """Short hidden temporary name in the destination's directory.

    The name is independent of the destination's name, so atomic writes never
    exceed Windows MAX_PATH (260) when the destination itself fits. Long
    ``.{name}.{uuid}.tmp`` names added ~37 characters and failed in deep
    HPO/evaluation trees with LongPathsEnabled=0.
    """
    return Path(path).with_name(f".{uuid.uuid4().hex[:16]}{suffix}")


def cleanup_temporary(path):
    """A cleanup failure must not replace the original publication exception."""
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass


def write_text_atomic(path, text, *, retry_timeout=2.0):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_sibling(path)
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        replace_file(temporary, path, retry_timeout=retry_timeout)
    finally:
        cleanup_temporary(temporary)


def write_json_atomic(path, value, *, retry_timeout=2.0):
    encoded = json.dumps(value, indent=2, sort_keys=False, allow_nan=False) + "\n"
    write_text_atomic(path, encoded, retry_timeout=retry_timeout)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
