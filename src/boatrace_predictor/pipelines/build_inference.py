"""Assemble an unlabeled inference dataset from collector tables."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from sqlalchemy.engine import Engine

from boatrace_predictor.pipelines.build_dataset import DatasetPipelineResult, run_build_dataset


def run_build_inference_dataset(
    engine: Engine,
    config_path: Path,
    output_dir: Path | None = None,
    as_of_mode: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> DatasetPipelineResult:
    """Build features for prediction without attaching finish labels."""
    return run_build_dataset(
        engine,
        config_path,
        output_dir=output_dir,
        include_labels=False,
        as_of_mode=as_of_mode,
        start_date=start_date,
        end_date=end_date,
    )
