"""Persistent user config and named run profiles store (~/.radan/config.json)."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any


class RadanConfigStore:
    """Thread-safe JSON store for saved model run profiles and last-used configuration."""

    def __init__(self, path: str | Path | None = None):
        if path is not None:
            self.path = Path(path)
        else:
            env_dir = os.environ.get("RADAN_CONFIG_DIR")
            base = Path(env_dir) if env_dir else (Path.home() / ".radan")
            self.path = base / "config.json"
        self._lock = threading.RLock()

    def load(self) -> dict[str, Any]:
        with self._lock:
            if not self.path.is_file():
                return {"schema": 1, "profiles": [], "last_run": None}
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("Invalid config format")
                data.setdefault("schema", 1)
                data.setdefault("profiles", [])
                data.setdefault("last_run", None)
                return data
            except Exception:
                return {"schema": 1, "profiles": [], "last_run": None}

    def save(self, data: dict[str, Any]):
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)

    def list_profiles(self) -> list[dict[str, Any]]:
        return list(self.load().get("profiles", []))

    def get_profile(self, key: str) -> dict[str, Any] | None:
        low = key.strip().lower()
        for p in self.list_profiles():
            if str(p.get("id", "")).lower() == low or str(p.get("name", "")).lower() == low:
                return p
        return None

    def save_profile(
        self,
        name: str,
        model_id: str,
        goal: str,
        config: dict[str, Any],
        measured: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            data = self.load()
            profiles: list[dict[str, Any]] = data.get("profiles", [])
            entry = {
                "id": uuid.uuid4().hex[:10],
                "name": name.strip() or f"{model_id} ({goal})",
                "model_id": model_id,
                "goal": goal,
                "config": dict(config),
                "measured": measured,
                "updated_at": round(time.time(), 2),
            }
            # Replace if same name exists (case-insensitive)
            profiles = [p for p in profiles if str(p.get("name", "")).lower() != entry["name"].lower()]
            profiles.insert(0, entry)
            data["profiles"] = profiles[:50]
            self.save(data)
            return entry

    def delete_profile(self, profile_id: str) -> bool:
        with self._lock:
            data = self.load()
            before = len(data.get("profiles", []))
            data["profiles"] = [p for p in data.get("profiles", []) if str(p.get("id")) != profile_id]
            if len(data["profiles"]) == before:
                return False
            self.save(data)
            return True

    def set_last_run(self, model_id: str, config: dict[str, Any]):
        with self._lock:
            data = self.load()
            data["last_run"] = {"model_id": model_id, "config": dict(config), "updated_at": round(time.time(), 2)}
            self.save(data)
