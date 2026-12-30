"""Optional program-only family. No exhibition, weather, or purchase decisions."""

import hashlib
import json
import shutil
import tempfile
from datetime import date
from functools import lru_cache
from pathlib import Path

from boatrace_predictor.features.schema import selected_feature_columns
from boatrace_predictor.inference.predictor import TrifectaPredictor
from boatrace_predictor.paper import OMURA, registry

COLUMNS = [
    c
    for c in selected_feature_columns(
        dict(basic=True, racer=True, motor=True, boat=True, relative=True)
    )
    if not c.startswith("exhibition_")
]


def _digest(folder):
    h = hashlib.sha256()
    for name in registry.MODEL_FILES:
        h.update(hashlib.sha256((folder / name).read_bytes()).digest())
    return h.hexdigest()


def _model(folder):
    model = TrifectaPredictor.from_dir(folder)
    if model.models.feature_columns != COLUMNS:
        raise ValueError("wrong program columns")
    return model


@lru_cache(maxsize=3)
def load(root, stadium):
    folder = root / "program"
    info = json.loads((folder / "manifest.json").read_text())
    train_end = date.fromisoformat(info["train_end"])
    validation_end = date.fromisoformat(info["validation_end"])
    if (
        stadium == OMURA
        or info["stadium_number"] != stadium
        or info["sha256"] != _digest(folder)
        or not train_end < validation_end < registry.FIXED
    ):
        raise ValueError("wrong program bundle")
    return info["sha256"], _model(folder)


def install(root, stadium, source):
    registry.load(root, registry.FIXED, stadium)
    if stadium == OMURA:
        raise ValueError("program family is separate from Omura")
    info = json.loads((source / "manifest.json").read_text())
    if info["stadium_number"] != stadium or info["sha256"] != _digest(source):
        raise ValueError("wrong program source")
    if not (root / "program").exists():
        with tempfile.TemporaryDirectory(dir=root) as temp:
            stage = Path(temp)
            shutil.copytree(source, stage / "program")
            load(stage, stadium)
            (stage / "program").rename(root / "program")
    version, _ = load(root, stadium)
    if version != info["sha256"]:
        raise ValueError("existing program model differs")
    return version


def save_manifest(folder, stadium, train_end, validation_end):
    _model(folder)
    info = dict(
        stadium_number=stadium,
        train_end=str(train_end),
        validation_end=str(validation_end),
        sha256=_digest(folder),
    )
    (folder / "manifest.json").write_text(json.dumps(info, indent=2))
