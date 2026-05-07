"""Config loader — reads YAML + env, returns dot-accessible namespace."""
from __future__ import annotations
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import yaml
from dotenv import load_dotenv

load_dotenv()


def _to_namespace(obj: Any) -> Any:
    """Recursively convert dicts to SimpleNamespace for dot-access."""
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_namespace(v) for v in obj]
    return obj


def load_config(path: str | Path | None = None) -> SimpleNamespace:
    """Load YAML config file. Returns dot-accessible namespace."""
    cfg_path = Path(path or os.getenv("DSE_AI_CONFIG", "config/config.yaml"))
    if not cfg_path.is_absolute():
        # resolve relative to project root (parent of utils/)
        cfg_path = Path(__file__).resolve().parent.parent / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = _to_namespace(raw)
    cfg._raw = raw
    cfg._path = str(cfg_path)
    cfg._project_root = str(cfg_path.parent.parent)
    return cfg


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent
