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
from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.datasets.validator import validate_dataset
from boatrace_predictor.features.builder import build_features
from boatrace_predictor.features.derived import DERIVED_LABELS
from boatrace_predictor.features.schema import selected_feature_columns
from boatrace_predictor.inference.predictor import TrifectaPredictor
from boatrace_predictor.paper import OMURA
from boatrace_predictor.paper.strategy import FLAGS
from boatrace_predictor.pipelines.predict_job import MODEL_FILES
from boatrace_predictor.repositories.snapshot import SnapshotRepository
from boatrace_predictor.training.trainer import save_finish_order_models, train_finish_order_models

FIXED = date(2026, 1, 1)
BASE = selected_feature_columns(FLAGS | {"derived": False})
# v011 trial number is the exclusion mask over the eight derived columns.
GRID = [
    BASE + [name for bit, name in enumerate(DERIVED_LABELS) if not mask & (1 << bit)]
    for mask in range(1 << len(DERIVED_LABELS))
]


def check_members(members, stadium):
    if (
        len(members) != 8
        or len(set(members)) != 8
        or any(type(i) is not int or i not in range(len(GRID)) for i in members)
        or (stadium == OMURA and tuple(members) != MODELS)
    ):
        raise ValueError("invalid stadium ensemble")


def quarter(day):
    return date(day.year, 1 + 3 * ((day.month - 1) // 3), 1)


def path(root, vintage):
    return root / "models" / vintage.strftime("%Y-%m")


def digest(folder, members=MODELS):
    h = hashlib.sha256()
    for i in members:
        for f in MODEL_FILES:
            file = folder / f"{i:03}" / f
            h.update(hashlib.sha256(file.read_bytes()).digest())
    return h.hexdigest()


def validate(folder, members=MODELS):
    models = {}
    for i in members:
        predictor = TrifectaPredictor.from_dir(folder / f"{i:03}")
        model = predictor.models
        if model.feature_columns != GRID[i]:
            raise ValueError(f"feature mismatch {i}")
        for j, stage in enumerate([model.first, model.second, model.third]):
            if stage.model.booster.num_feature() != len(model.feature_columns) + j:
                raise ValueError(f"model width mismatch {i}")
        models[i] = predictor
    return models


@lru_cache(maxsize=3)
def load(root, vintage, stadium=OMURA):
    folder = path(root, vintage)
    meta = json.loads((folder / "manifest.json").read_text())
    if meta.get("stadium_number", OMURA) != stadium:
        raise ValueError(f"wrong stadium for model bundle {folder}")
    members = meta["models"]
    check_members(members, stadium)
    if meta["start"] != str(vintage) or digest(folder, members) != meta["sha256"]:
        raise ValueError(f"invalid model bundle {folder}")
    return meta["sha256"], validate(folder, members)


def publish(root, vintage, build, stadium=OMURA, members=MODELS):
    check_members(members, stadium)
    target = path(root, vintage)
    if target.exists():
        version, models = load(root, vintage, stadium)
        if list(models) != list(members):
            raise ValueError("existing model selection differs")
        return version
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        source = build(stage)
        validate(stage, members)
        info = dict(
            stadium_number=stadium,
            start=str(vintage),
            train=str(vintage.replace(year=vintage.year - 4)),
            validation=str(vintage.replace(year=vintage.year - 1)),
            models=members,
            source=source,
            sha256=digest(stage, members),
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


def historical(tables, stadium):
    if set(tables["races"]["stadium_number"]) != {stadium}:
        raise ValueError("unexpected stadium in history")
    built = build_race_dataset(tables, stadium_numbers=[stadium], as_of_mode="historical")
    validate_dataset(built.entries, built.races)
    if built.entries.is_empty() or set(built.entries["stadium_number"]) != {stadium}:
        raise ValueError("no history for requested stadium")
    return built.entries, build_features(built.entries, FLAGS).frame


def training_data(root, engine, vintage, stadium=OMURA):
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
    if set(e["stadium_number"]) != {stadium}:
        raise ValueError("wrong archive")
    last = e["race_date"].max()
    e = e.select(fields)
    if end > last and engine is not None:
        tables = SnapshotRepository(engine).fetch_dataset_tables(
            [stadium], last + timedelta(days=1), end
        )
        if not tables["races"].is_empty():
            entries, features = historical(tables, stadium)
            shift = pl.col("race_id") + e["race_id"].max()
            e = pl.concat([e, entries.select(fields).with_columns(shift)], how="vertical_relaxed")
            f = pl.concat(
                [f, features.select(f.columns).with_columns(shift)], how="vertical_relaxed"
            )

    def split(lo, hi, months):
        rows = e.filter(pl.col("race_date").is_between(lo, hi, closed="left"))
        usable = rows.filter(pl.col("is_trainable"))
        if usable["race_date"].dt.strftime("%Y-%m").n_unique() != months:
            raise ValueError("incomplete training months")
        keys = ["race_id", "entry_number"]
        data = f.join(rows.select("race_id").unique(), on="race_id", how="semi")
        boats = usable.group_by("race_id").agg(pl.col("entry_number").sort())
        if (
            not (boats["entry_number"] == [1, 2, 3, 4, 5, 6]).all()
            or usable["finish_place"].null_count()
            or not data.select(keys).sort(keys).equals(rows.select(keys).sort(keys))
        ):
            raise ValueError("incomplete training entries")
        return rows, data

    return *split(start, validation, 36), *split(validation, vintage, 12)


def parameters():
    return load_yaml_config(Path("configs/models/lightgbm.yaml")) | {"n_jobs": 1}


def refresh(root, engine, day, stadium=OMURA, *, members=None):
    vintage = quarter(day)
    params = parameters()
    if stadium != OMURA and vintage != FIXED:
        _, fixed = load(root, FIXED, stadium)
        members = list(fixed)
        info = json.loads((path(root, FIXED) / "manifest.json").read_text())
        params = info["source"]["params"]
    if members is None:
        if stadium != OMURA:
            raise ValueError("select the stadium ensemble before training")
        members = MODELS

    def train(stage):
        e, f, v, w = training_data(root, engine, vintage, stadium)
        for i in members:
            model = train_finish_order_models(e, f, GRID[i], params, 42, v, w)
            save_finish_order_models(model, stage / f"{i:03}")
        return dict(
            mode="historical",
            train_races=e.filter(pl.col("is_trainable"))["race_id"].n_unique(),
            validation_races=v.filter(pl.col("is_trainable"))["race_id"].n_unique(),
            seed=42,
            params=params,
        )

    return publish(root, vintage, train, stadium, members)
