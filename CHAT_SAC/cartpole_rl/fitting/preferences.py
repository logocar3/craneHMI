"""Remember mapping drafts, never approval or an accepted recording."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import uuid

from .data import SignalMapping, schema_fingerprint, suggest_mapping


class MappingPreferences:
    """A small atomic JSON store at the application-selected user path.

    ``prefill`` always returns a *draft* mapping and its source description.
    This module has no persisted 'accepted' flag. A GUI restart, file change,
    or reimport must still pass through explicit user confirmation.
    """

    def __init__(self, path):
        self.path = Path(path).expanduser()
        self.last_error = None

    def _read(self):
        self.last_error = None
        if not self.path.is_file():
            return {"schema_version": 1, "profiles": {}}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if (not isinstance(data, dict) or data.get("schema_version") != 1 or
                    not isinstance(data.get("profiles"), dict)):
                raise ValueError("Unsupported signal-mapping preferences format")
            return data
        except (OSError, ValueError, TypeError) as exc:
            self.last_error = f"Remembered mapping could not be loaded: {exc}"
            return {"schema_version": 1, "profiles": {}}

    def prefill(self, recording):
        values = self._read()
        fingerprint = schema_fingerprint(recording)
        profiles = values.get("profiles", {})
        saved = profiles.get(fingerprint)
        source = "remembered mapping for this signal layout"
        if saved is None:
            saved = values.get("last_mapping")
            source = "last mapping, with unavailable signals cleared"
        if saved is not None:
            try:
                mapping = SignalMapping.from_dict(saved.get("mapping", saved))
                draft = mapping.to_dict()
                for name in ("time_key", "input_key", "position_key", "angle_key"):
                    if draft[name] not in recording.signals:
                        draft[name] = None
                return SignalMapping.from_dict(draft), source + " — confirmation required"
            except (ValueError, TypeError, AttributeError) as exc:
                self.last_error = f"Remembered mapping was invalid: {exc}"
        return suggest_mapping(recording), "signal-name suggestions — confirmation required"

    def last_source_path(self):
        """Return the previous file location for an unconfirmed import draft."""
        value = self._read().get("last_source_path")
        return value if isinstance(value, str) and value else None

    def remember(self, recording, mapping):
        if not isinstance(mapping, SignalMapping):
            mapping = SignalMapping.from_dict(mapping)
        data = mapping.to_dict()
        for name in ("time_key", "input_key", "position_key", "angle_key"):
            if data[name] is not None and data[name] not in recording.signals:
                raise ValueError(f"Cannot remember a missing signal: {data[name]}")
        fingerprint = schema_fingerprint(recording)
        # Rebuild the stored objects rather than echoing unknown flags from a
        # tampered/older file. Only mapping values and provenance are retained.
        previous = self._read()
        profiles = {}
        for key, value in previous.get("profiles", {}).items():
            try:
                clean = SignalMapping.from_dict(value.get("mapping", value)).to_dict()
                profiles[key] = {"mapping": clean, "updated_utc": value.get("updated_utc")}
            except (ValueError, TypeError, AttributeError):
                continue
        profile = {"mapping": data, "updated_utc": datetime.now(timezone.utc).isoformat()}
        profiles[fingerprint] = profile
        # Retain the most recently used 100 signal layouts, keeping the file
        # small even if the viewer is used for many distinct experiments.
        profiles = dict(sorted(profiles.items(), key=lambda item: item[1].get("updated_utc") or "")[-100:])
        result = {"schema_version": 1, "profiles": profiles, "last_mapping": profile,
                  "last_source_path": str(recording.path)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(result, handle, indent=2, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
        return self.path


__all__ = ["MappingPreferences"]
