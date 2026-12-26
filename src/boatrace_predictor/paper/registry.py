"""Content-verified, immutable monthly vintages. All dates here are JST."""

import hashlib
import json
import shutil
import tempfile
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import polars as pl

from boatrace_predictor.backtesting.votes import MODELS
from boatrace_predictor.config import load_yaml_config
from boatrace_predictor.features.schema import selected_feature_columns
from boatrace_predictor.inference.predictor import TrifectaPredictor
from boatrace_predictor.paper.strategy import FLAGS
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from boatrace_predictor.pipelines.predict_job import MODEL_FILES
from boatrace_predictor.training.trainer import save_finish_order_models, train_finish_order_models

FIXED = date(2026, 1, 1)
BASE = selected_feature_columns(FLAGS | {"derived": False})
EXTRA = {
    244: "local_national_win_diff national_third_pct exhibition_st_delta",
    220: "local_national_win_diff national_third_pct inside_st_margin",
    199: "exhibition_st_delta inside_win_margin inside_st_margin",
    49: "national_third_pct course_shift exhibition_st_delta outside_win_margin outside_st_margin",
    227: "course_shift exhibition_st_delta inside_win_margin",
    255: "",
    214: "local_national_win_diff exhibition_st_delta inside_st_margin",
    69: "national_third_pct exhibition_st_delta inside_win_margin "
    "inside_st_margin outside_st_margin",
}


def quarter(day):
    return date(day.year, 1 + 3 * ((day.month - 1) // 3), 1)


def path(root, vintage):
    return root / "models" / vintage.strftime("%Y-%m")


def digest(folder):
    h = hashlib.sha256()
    for i in MODELS:
        for f in MODEL_FILES:
            file = folder / f"{i:03}" / f
            h.update(hashlib.sha256(file.read_bytes()).digest())
    return h.hexdigest()


def validate(folder):
    models = {}
    for i in MODELS:
        predictor = TrifectaPredictor.from_dir(folder / f"{i:03}")
        model = predictor.models
        if model.feature_columns != BASE + EXTRA[i].split():
            raise ValueError(f"feature mismatch {i}")
        for j, stage in enumerate([model.first, model.second, model.third]):
            if stage.model.booster.num_feature() != len(model.feature_columns) + j:
                raise ValueError(f"model width mismatch {i}")
        models[i] = predictor
    return models


@lru_cache(maxsize=3)
def load(root, vintage):
    folder = path(root, vintage)
    meta = json.loads((folder / "manifest.json").read_text())
    if meta["start"] != str(vintage) or digest(folder) != meta["sha256"]:
        raise ValueError(f"invalid model bundle {folder}")
    return meta["sha256"], validate(folder)


def publish(root, vintage, build):
    target = path(root, vintage)
    if target.exists():
        return load(root, vintage)[0]
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        source = build(stage)
        validate(stage)
        info = dict(
            start=str(vintage),
            train=str(vintage.replace(year=vintage.year - 4)),
            validation=str(vintage.replace(year=vintage.year - 1)),
            models=MODELS,
            source=source,
            sha256=digest(stage),
        )
        (stage / "manifest.json").write_text(json.dumps(info, indent=2))
        stage.rename(target)
    return info["sha256"]


def bootstrap(root, artifacts, day):
    source = artifacts / "wf_fixed/three"
    for v in sorted({FIXED, quarter(day)}):
        src = source / v.strftime("%Y-%m")
        if v != FIXED and not src.exists():
            continue

        def copy(stage, src=src):
            for i in MODELS:
                shutil.copytree(src / f"{i:03}", stage / f"{i:03}")
            return str(src)

        publish(root, v, copy)
    seed = Path((artifacts / "v011_grid/input").read_text().strip()).parent / "dataset"
    root.mkdir(parents=True, exist_ok=True)
    for name in ("entries", "features"):
        dest = root / f"{name}.parquet"
        if not dest.exists():
            temp = dest.with_suffix(".tmp")
            shutil.copyfile(seed / dest.name, temp)
            temp.replace(dest)


def training_data(root, engine, vintage):
    # Keep the archive immutable. Collector race IDs can collide with archived IDs.
    start = vintage.replace(year=vintage.year - 4)
    validation = vintage.replace(year=vintage.year - 1)
    end = vintage - timedelta(days=1)
    e = pl.read_parquet(root / "entries.parquet")
    f = pl.read_parquet(root / "features.parquet")
    fields = [
        "race_id",
        "race_date",
        "entry_number",
        "is_trainable",
        "finish_place",
        "first_place",
        "second_place",
    ]
    if set(e["stadium_number"]) != {24}:
        raise ValueError("wrong archive")
    last = e["race_date"].max()
    e = e.select(fields)
    if end > last:
        new = run_build_dataset(
            engine,
            Path("configs/experiments/v011_derived.yaml"),
            as_of_mode="exploratory",
            start_date=last + timedelta(days=1),
            end_date=end,
        )
        if new.entries.is_empty():
            raise ValueError("no new training data")
        offset = e["race_id"].max()
        shift = pl.col("race_id") + offset
        e = pl.concat([e, new.entries.select(fields).with_columns(shift)], how="vertical_relaxed")
        f = pl.concat(
            [f, new.features.select(f.columns).with_columns(shift)], how="vertical_relaxed"
        )

    def split(lo, hi, months):
        rows = e.filter(pl.col("race_date").is_between(lo, hi, closed="left"))
        usable = rows.filter(pl.col("is_trainable"))
        if usable["race_date"].dt.strftime("%Y-%m").n_unique() != months:
            raise ValueError("incomplete training months")
        if usable.height != 6 * usable["race_id"].n_unique():
            raise ValueError("incomplete training entries")
        return rows, f.join(rows.select("race_id").unique(), on="race_id", how="semi")

    return *split(start, validation, 36), *split(validation, vintage, 12)


def refresh(root, engine, day):
    vintage = quarter(day)

    def train(stage):
        e, f, v, w = training_data(root, engine, vintage)
        params = load_yaml_config(Path("configs/models/lightgbm.yaml")) | {"n_jobs": 1}
        for i in MODELS:
            model = train_finish_order_models(e, f, BASE + EXTRA[i].split(), params, 42, v, w)
            save_finish_order_models(model, stage / f"{i:03}")
        return dict(
            mode="historical", train_rows=len(e), validation_rows=len(v), seed=42, params=params
        )

    return publish(root, vintage, train)
