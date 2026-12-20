"""Load LightGBM parameters referenced by an experiment YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from boatrace_predictor.config import load_yaml_config


def resolve_model_config_path(experiment_path: Path, model_config: str) -> Path:
    candidate = Path(model_config)
    if candidate.is_file():
        return candidate
    relative = experiment_path.parent / candidate
    if relative.is_file():
        return relative
    repo_relative = Path.cwd() / candidate
    if repo_relative.is_file():
        return repo_relative
    raise FileNotFoundError(f"model config not found: {model_config}")


def load_model_params(experiment_path: Path, experiment: dict[str, Any]) -> dict[str, Any]:
    model = experiment["model"]
    config_path = resolve_model_config_path(experiment_path, str(model["config"]))
    params = load_yaml_config(config_path)
    return params
