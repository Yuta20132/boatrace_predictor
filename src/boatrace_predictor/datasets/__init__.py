"""Dataset assembly from collector tables."""

from boatrace_predictor.datasets.builder import DatasetBuildResult, build_race_dataset
from boatrace_predictor.datasets.labels import attach_finish_labels
from boatrace_predictor.datasets.loader import LoadedDataset, load_processed_dataset
from boatrace_predictor.datasets.splitter import assign_splits
from boatrace_predictor.datasets.validator import validate_dataset

__all__ = [
    "DatasetBuildResult",
    "LoadedDataset",
    "assign_splits",
    "attach_finish_labels",
    "build_race_dataset",
    "load_processed_dataset",
    "validate_dataset",
]
