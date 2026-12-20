"""Experiment run IDs and artifact directory layout."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

JST = ZoneInfo("Asia/Tokyo")


def new_run_id(now: datetime | None = None) -> str:
    stamp = now.astimezone(JST) if now is not None else datetime.now(JST)
    return stamp.strftime("%Y%m%d_%H%M%S")


def run_directory(artifact_dir: Path, experiment: str, run_id: str) -> Path:
    return Path(artifact_dir) / "experiments" / experiment / run_id


def git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    value = completed.stdout.strip()
    return value or None


def write_resolved_config(path: Path, config: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")


def write_metadata(path: Path, payload: dict[str, Any]) -> None:
    body = dict(payload)
    body.setdefault("written_at_utc", datetime.now(UTC).isoformat())
    path.write_text(json.dumps(body, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected mapping in {path}")
    return payload
