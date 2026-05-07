"""Simple disk cache for HTTP responses & expensive computations.

Uses JSON for serialisable payloads and pickle as fallback. Keys are
SHA1 of the input string. TTL is enforced via mtime check.
"""
from __future__ import annotations
import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Any
from .config import project_root


class DiskCache:
    def __init__(self, cache_dir: str = "data/cache", ttl_seconds: int = 300):
        self.dir = Path(cache_dir)
        if not self.dir.is_absolute():
            self.dir = project_root() / self.dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ttl = ttl_seconds

    def _key(self, raw: str) -> Path:
        h = hashlib.sha1(raw.encode("utf-8")).hexdigest()
        return self.dir / f"{h}.cache"

    def get(self, key: str, ttl: int | None = None) -> Any | None:
        path = self._key(key)
        if not path.exists():
            return None
        ttl = self.ttl if ttl is None else ttl
        if ttl > 0 and (time.time() - path.stat().st_mtime) > ttl:
            return None
        try:
            with path.open("rb") as f:
                magic = f.read(4)
                f.seek(0)
                if magic[:1] == b"{" or magic[:1] == b"[":
                    return json.loads(f.read().decode("utf-8"))
                return pickle.load(f)
        except Exception:
            return None

    def set(self, key: str, value: Any) -> None:
        path = self._key(key)
        try:
            data = json.dumps(value).encode("utf-8")
            with path.open("wb") as f:
                f.write(data)
        except (TypeError, ValueError):
            with path.open("wb") as f:
                pickle.dump(value, f)

    def clear(self) -> int:
        n = 0
        for p in self.dir.glob("*.cache"):
            p.unlink()
            n += 1
        return n
