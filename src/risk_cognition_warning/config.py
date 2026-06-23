from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _deep_update(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (update or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = value
    return out


def read_yaml(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def write_yaml(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)


def load_config(extra_paths: Optional[Iterable[Path]] = None) -> Dict[str, Any]:
    cfg = read_yaml(PROJECT_ROOT / "configs" / "default.yaml")
    for path in extra_paths or []:
        cfg = _deep_update(cfg, read_yaml(Path(path)))
    return cfg


def resolve_project_path(path_like: str) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def prepare_project_dirs(cfg: Dict[str, Any]) -> Dict[str, Path]:
    project = cfg["project"]
    dirs = {
        "output": resolve_project_path(project["output_dir"]),
        "logs": resolve_project_path(project["log_dir"]),
        "cache": resolve_project_path(project["cache_dir"]),
        "tables": resolve_project_path(project["table_dir"]),
        "figures": resolve_project_path(project["figure_dir"]),
        "sumo": resolve_project_path(project["sumo_dir"]),
        "docs": PROJECT_ROOT / "docs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def resolve_data_root(requested: str, cfg: Dict[str, Any]) -> tuple[Path, Optional[str]]:
    requested_path = Path(requested)
    if requested_path.exists():
        return requested_path, None
    default_path = Path(cfg["data"].get("default_root", ""))
    accepted = {str(Path(x)).replace("\\", "/").lower() for x in cfg["data"].get("accepted_missing_aliases", [])}
    requested_norm = str(requested_path).replace("\\", "/").lower()
    if requested_norm in accepted and default_path.exists():
        return default_path, f"requested data root {requested_path} was missing; resolved to real dataset {default_path}"
    raise FileNotFoundError(f"Data root does not exist: {requested_path}")

