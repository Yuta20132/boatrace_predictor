"""Offline, chronological stadium experiments used by the Jupyter workbook."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl

from boatrace_predictor.backtesting.conditions import KIND, outcomes, settle, summarize
from boatrace_predictor.datasets.splitter import assign_splits, attach_split_to_entries
from boatrace_predictor.evaluation.feature_importance import write_feature_importance
from boatrace_predictor.features.builder import build_features
from boatrace_predictor.features.schema import selected_feature_columns
from boatrace_predictor.inference.predictor import TrifectaPredictor
from boatrace_predictor.models.finish_order.trifecta import trifecta_combinations
from boatrace_predictor.paper import registry, strategy
from boatrace_predictor.training.start_timing import SCORE, fit_start_timing, st_labels
from boatrace_predictor.training.trainer import save_finish_order_models, train_finish_order_models

COMBOS = ["-".join(map(str, key)) for key in trifecta_combinations()]
BASE = strategy.FLAGS | {"derived": False, "wind_components": False}
STAGES = {
    "v001": BASE,
    "v002": BASE | {"racer_history": True},
    "v003": BASE | {"course": True},
    "v004": BASE | {"motor_history": True},
    "v006": BASE,
    "v007": BASE | {"interaction": True},
    "v008": BASE | {"wind_components": True},
    "v011": strategy.FLAGS,
}
TABLES = (
    "stadiums",
    "races",
    "race_entries",
    "source_fetches",
    "race_programs",
    "entry_programs",
    "entry_previews",
    "race_weather",
    "race_conditions",
    "race_results",
    "entry_results",
)
TRAIN_END = date(2024, 12, 31)
TEST_END = date(2026, 11, 30)


def read_snapshot(file: Path, stadium: int, years=range(2022, 2027)):
    with ZipFile(file) as archive:
        tables = {
            name: pl.concat(
                [pl.read_parquet(archive.read(f"{year}/{name}.parquet")) for year in years],
                how="vertical_relaxed",
            )
            for name in TABLES
        }
    for name in ("races", "stadiums"):
        if set(tables[name]["stadium_number"]) != {stadium}:
            raise ValueError("snapshot stadium mismatch")
    for name, key in (("stadiums", "stadium_number"), ("source_fetches", "id")):
        tables[name] = tables[name].unique()
        if tables[name][key].n_unique() != len(tables[name]):
            raise ValueError(f"conflicting {name}")
    return tables


def races_from(entries):
    races = entries.unique("race_id").select(
        "race_id",
        "race_date",
        "race_number",
        "stadium_number",
        "evaluation_kind",
        "is_trainable",
        "first_place",
        "second_place",
        "third_place",
    )
    return assign_splits(
        races,
        train_start=date(2022, 1, 1),
        train_end=TRAIN_END,
        validation_start=date(2025, 1, 1),
        validation_end=date(2025, 12, 31),
        test_start=registry.FIXED,
        test_end=TEST_END,
    ).sort("race_id")


def read_payouts(file):
    return pl.read_csv(
        file,
        schema_overrides={
            "race_date": pl.Date,
            "combination": pl.String,
            "refund_entries": pl.String,
        },
    )


def labeled(entries, payouts, split):
    races = races_from(entries).filter(pl.col("split") == split, pl.col("is_trainable"))
    if set(races["evaluation_kind"]) != {KIND}:
        raise ValueError("expected historical bulk evaluation")
    return outcomes(races, payouts).sort("race_id")


def race_features(features, paid):
    frame = features.join(paid.select("race_id"), on="race_id", how="semi").sort(
        "race_id", "entry_number"
    )
    if not frame["race_id"].equals(paid["race_id"].repeat_by(6).explode()):
        raise ValueError("missing or unordered races")
    return frame


def probabilities(predictor, frame):
    return np.vstack([predictor.predict_batch(part) for part in frame.iter_slices(6 * 192)])


def evaluate(probs, paid):
    if (
        probs.shape != (len(paid), 120)
        or not np.isfinite(probs).all()
        or (probs < 0).any()
        or not np.allclose(probs.sum(axis=1), 1)
    ):
        raise ValueError("invalid distribution")
    actual = np.array([COMBOS.index(t) for t in paid["actual"]])
    correct = probs[np.arange(len(paid)), actual]
    order = np.argsort(-probs, axis=1, kind="stable")
    bets = settle(
        pl.DataFrame(
            dict(
                race_id=paid["race_id"],
                ticket=[COMBOS[i] for i in order[:, 0]],
                probability=probs.max(axis=1),
            )
        ),
        paid,
    )
    scores = dict(
        log_loss=float(-np.log(np.maximum(correct, 1e-15)).mean()),
        brier=float((1 - 2 * correct + (probs**2).sum(axis=1)).mean()),
        **{
            f"top{k}": float((order[:, :k] == actual[:, None]).any(axis=1).mean())
            for k in (1, 5, 10)
        },
    )
    return scores | summarize(bets), bets


def conditional_probabilities(probs):
    """Split a 120-way distribution into 6, 6×5 and 6×5×4 conditional tables."""
    if (
        probs.ndim != 2
        or probs.shape[1] != 120
        or not np.isfinite(probs).all()
        or (probs <= 0).any()
        or not np.allclose(probs.sum(axis=1), 1)
    ):
        raise ValueError("expected positive 120-way distributions")
    joint = probs.reshape(-1, 6, 5, 4)
    pair = joint.sum(axis=3)
    first = pair.sum(axis=2)
    return first, pair / first[:, :, None], joint / pair[:, :, :, None]


def _scale(values, power):
    scaled = values**power
    return scaled / scaled.sum(axis=-1, keepdims=True)


def fit_powers(predictions, paid):
    """Learn one shared power per finish position from validation log loss only."""
    if (
        set(paid["split"]) != {"validation"}
        or paid["race_date"].max() >= registry.FIXED
        or not predictions
        or any(len(p) != len(paid) for p in predictions)
    ):
        raise ValueError("expected aligned validation races")
    index = np.array([COMBOS.index(c) for c in paid["actual"]])
    # Each training example uses only the observed prefix for this conditional loss.
    positions = np.unravel_index(index, (6, 5, 4))
    rows = np.arange(len(paid))
    tables = [conditional_probabilities(p) for p in predictions]
    powers = []
    for k, pos in enumerate(positions):
        conditionals = np.stack([t[k][(rows, *positions[:k])] for t in tables])

        def loss(power, values=conditionals, target=pos):
            observed = _scale(values, power)[:, rows, target]
            return float(-np.log(observed).mean())

        powers.append(min((i / 100 for i in range(70, 131)), key=loss))
    return powers


def calibrate(probs, powers):
    first, second, third = (
        _scale(p, power) for p, power in zip(conditional_probabilities(probs), powers, strict=True)
    )
    joint = first[:, :, None, None] * second[:, :, :, None] * third
    return joint.reshape(-1, 120)


@dataclass
class Study:
    stadium: int
    folder: Path
    tables: dict
    entries: pl.DataFrame
    features: pl.DataFrame
    validation: pl.DataFrame

    @classmethod
    def prepare(cls, stadium, archive, payout_file, folder):
        if stadium not in range(1, 24):
            raise ValueError("expected a new stadium, 1–23")
        tables = read_snapshot(archive, stadium, range(2022, 2026))
        entries, features = registry.historical(tables, stadium)
        entries = attach_split_to_entries(entries, races_from(entries))
        paid = labeled(entries, read_payouts(payout_file), "validation")
        if entries["race_date"].max() >= registry.FIXED:
            raise ValueError("test races in validation search")
        folder.mkdir(parents=True, exist_ok=True)
        return cls(stadium, folder, tables, entries, features, paid)

    def _fit(self, features, columns, folder):
        train = self.entries.filter(pl.col("split") == "train")
        validation = self.entries.filter(pl.col("split") == "validation")
        model = train_finish_order_models(
            train, features, columns, registry.parameters(), 42, validation, features
        )
        save_finish_order_models(model, folder)
        predictor = TrifectaPredictor(model)
        frame = race_features(features, self.validation)
        return probabilities(predictor, frame)

    def stage(self, name):
        flags = STAGES[name]
        folder = self.folder / name
        folder.mkdir(exist_ok=True)
        if name == "v004" and not (self.entries["motor_id"] > 0).any():
            raise ValueError("missing motor IDs")
        features = build_features(self.entries, flags, self.tables).frame
        columns = selected_feature_columns(flags)
        if name == "v006":
            features = fit_start_timing(
                self.entries,
                features,
                st_labels(self.tables),
                TRAIN_END,
                "historical",
                42,
                folder,
            )
            columns.append(SCORE)
        probs = self._fit(features, columns, folder)
        model = TrifectaPredictor.from_dir(folder).models
        write_feature_importance(model, folder / "importance.csv")
        score, bets = evaluate(probs, self.validation)
        bets.write_parquet(folder / "validation.parquet")
        return dict(model=name, columns=len(columns), **score), probs

    def grid(self, workers=3, progress=print):
        plan = registry.GRID
        parent = self.folder / "grid"
        parent.mkdir(exist_ok=True)

        def trial(index):
            folder = parent / f"{index:03}"
            columns = plan[index]
            probs = self._fit(self.features, columns, folder)
            score, bets = evaluate(probs, self.validation)
            bets.write_parquet(folder / "validation.parquet")
            band = summarize(
                bets.filter(pl.col("probability").is_between(0.12, 0.15, closed="left"))
            )
            return dict(
                trial=index,
                split="validation",
                added=",".join(columns[len(registry.BASE) :]),
                **score,
                band_bets=band["bets"],
                band_return=band["return_pct"],
            )

        results = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, row in enumerate(pool.map(trial, range(len(plan))), 1):
                results.append(row)
                if i == 1 or i % 16 == 0:
                    pl.DataFrame(results).write_csv(self.folder / "grid.csv")
                    progress(f"v011  {i} / {len(plan)}")
        return pl.DataFrame(results)


def rank_members(grid):
    """Equal weight to prediction quality and historical settlement on validation."""
    if set(grid["split"]) != {"validation"} or sorted(grid["trial"]) != list(range(256)):
        raise ValueError("complete validation grid required")
    ranked = (
        grid.filter(pl.col("band_bets") >= 100)
        .with_columns(
            score=pl.col("log_loss").rank()
            + pl.col("top1").rank(descending=True)
            + pl.col("return_pct").rank(descending=True)
            + pl.col("band_return").rank(descending=True)
        )
        .sort("score", "log_loss", "trial")
    )
    if len(ranked) < 8:
        raise ValueError("insufficient validation candidates")
    return ranked


def search_rules(study, members):
    from boatrace_predictor.backtesting.vote_search import VoteGrid, search_votes
    from boatrace_predictor.backtesting.votes import collect_votes

    frames = {
        i: pl.read_parquet(study.folder / "grid" / f"{i:03}" / "validation.parquet")
        for i in members
    }
    for frame in frames.values():
        if (
            not frame.select("race_id", "split", "actual", "race_date")
            .sort("race_id")
            .equals(study.validation.select("race_id", "split", "actual", "race_date"))
        ):
            raise ValueError("different validation races")
    voted = collect_votes(frames, members=members)
    grid = VoteGrid(minimum=120)
    keys = ["low", "high", "threshold"]
    ranking = search_votes(voted, grid)
    h1 = pl.col("race_date").dt.month() <= 6
    for part, mask in [("h1", h1), ("h2", ~h1)]:
        scores = search_votes(voted.filter(mask), grid)
        ranking = ranking.join(
            scores.select(
                *keys, pl.col("bets").alias(f"{part}_bets"), pl.col("return_pct").alias(part)
            ),
            on=keys,
            validate="1:1",
        )
    ranking = ranking.with_columns(
        eligible=pl.col("eligible") & (pl.min_horizontal("h1_bets", "h2_bets") >= 40),
        worst_half=pl.min_horizontal("h1", "h2"),
    ).sort(
        ["eligible", "worst_half", "return_pct", "bets", *keys],
        descending=[True, True, True, True, False, False, False],
        nulls_last=True,
    )
    ranking.write_csv(study.folder / "rules.csv")
    return ranking


def freeze(study, members, ranking):
    registry.check_members(members, study.stadium)
    eligible = ranking.filter(pl.col("eligible"))
    if eligible.is_empty():
        raise ValueError("no qualifying purchase rule")
    rule = eligible.select("low", "high", "threshold").row(0, named=True)
    selection = dict(
        stadium=study.stadium,
        members=members,
        rule=rule,
        last_validation_date="2025-12-31",
        params=registry.parameters(),
        digest=registry.digest(study.folder / "grid", members),
    )
    path = study.folder / "selection.json"
    if path.exists() and json.loads(path.read_text()) != selection:
        raise ValueError("selection already frozen, use a fresh experiment directory")
    path.write_text(json.dumps(selection, indent=2))
    return selection


def prepare_bundle(study, archive, base):
    """Register exactly the validated eight members, never modifying Omura."""
    from shutil import copyfile
    from tempfile import TemporaryDirectory

    from boatrace_predictor.paper import venue_root

    selected = json.loads((study.folder / "selection.json").read_text())
    stadium, members = selected["stadium"], selected["members"]
    if stadium != study.stadium or stadium == 24:
        raise ValueError("selection stadium mismatch")
    registry.check_members(members, stadium)
    grid = study.folder / "grid"
    if registry.digest(grid, members) != selected["digest"]:
        raise ValueError("selected models have changed")
    root = venue_root(base, stadium)
    tables = read_snapshot(archive, stadium)
    tables["races"] = tables["races"].filter(pl.col("race_date") <= TEST_END)
    entries, features = registry.historical(tables, stadium)
    before = entries.filter(pl.col("race_date") < registry.FIXED)
    if not before.equals(study.entries.drop("split")):
        raise ValueError("training archive changed after validation")

    def copy(stage):
        for i in members:
            (stage / f"{i:03}").mkdir()
            for name in registry.MODEL_FILES:
                copyfile(grid / f"{i:03}" / name, stage / f"{i:03}" / name)
        return dict(
            mode="historical",
            params=selected["params"],
            seed=42,
            train_races=before.filter(pl.col("is_trainable"), pl.col("race_date") <= TRAIN_END)[
                "race_id"
            ].n_unique(),
            validation_races=len(study.validation),
        )

    root.parent.mkdir(parents=True, exist_ok=True)
    if not (root / "entries.parquet").exists():
        with TemporaryDirectory(dir=root.parent) as tmp:
            stage = Path(tmp) / "bundle"
            stage.mkdir()
            entries.write_parquet(stage / "entries.parquet")
            features.write_parquet(stage / "features.parquet")
            registry.training_data(stage, None, registry.FIXED, stadium)
            registry.publish(stage, registry.FIXED, copy, stadium, members)
            if root.exists():
                # A status check may have created the ledger before the first installation.
                if any((root / name).exists() for name in ("features.parquet", "models")):
                    raise ValueError("existing incomplete archive")
                for name in ("features.parquet", "models", "entries.parquet"):
                    (stage / name).rename(root / name)
            else:
                stage.rename(root)
    if (
        not pl.read_parquet(root / "entries.parquet").equals(entries)
        or not pl.read_parquet(root / "features.parquet").equals(features)
        or registry.load(root, registry.FIXED, stadium)[0] != selected["digest"]
    ):
        raise ValueError("existing archive differs from selection")
    return root


def compare_fixed(root, stadium, payout_file, output, selection=None):
    """Score only post-training races. Use the same mean and ticket votes as the service."""
    from boatrace_predictor.backtesting.votes import VoteRule, collect_votes

    entries = pl.read_parquet(root / "entries.parquet")
    if set(entries["stadium_number"]) != {stadium}:
        raise ValueError("wrong stadium in test archive")
    paid = labeled(entries, read_payouts(payout_file), "test")
    frame = race_features(pl.read_parquet(root / "features.parquet"), paid)
    version, models = registry.load(root, registry.FIXED, stadium)
    frames, mean = {}, np.zeros((len(paid), 120))
    for i, predictor in models.items():
        prob = probabilities(predictor, frame)
        direct = predictor.predict_race(frame.head(6))
        np.testing.assert_allclose(prob[0], [p.probability for p in direct], atol=1e-12)
        mean += prob / len(models)
        frames[i] = evaluate(prob, paid)[1]
    metrics, top = evaluate(mean, paid)
    if stadium == 24:
        decisions = []
        for j, race in enumerate(frame.iter_slices(6)):
            tops = [(m["ticket"][j], m["probability"][j]) for m in frames.values()]
            try:
                decision = strategy.decide(race, tops, "fixed")
            except ValueError:
                continue
            if decision["decisions"]["at_least_two"] == "buy":
                decisions.append({"race_id": race["race_id"][0], "ticket": decision["ticket"]})
        bets = settle(
            pl.DataFrame(decisions, schema={"race_id": pl.Int64, "ticket": pl.String}), paid
        )
    else:
        if (
            selection is None
            or selection["stadium"] != stadium
            or selection["digest"] != version
            or selection["members"] != list(models)
        ):
            raise ValueError("test requires the frozen stadium selection")
        votes = collect_votes(frames, members=selection["members"])
        rule = selection["rule"]
        selected = VoteRule(rule["low"], rule["high"]).apply(votes)
        bets = selected.filter(pl.col("count") >= rule["threshold"])
    output.mkdir(parents=True, exist_ok=True)
    top.write_parquet(output / "test.parquet")
    bets = bets.sort("race_date", "race_number")
    bets.select(
        "race_date", "race_number", "ticket", "actual", "hit", "refund_yen", "payout_yen", "net_yen"
    ).write_csv(output / "paper.csv")
    summary = dict(
        stadium=stadium,
        evaluation_kind=KIND,
        races=len(paid),
        version=version,
        **{k: metrics[k] for k in ("log_loss", "brier", "top1", "top5", "top10")},
        all_return=metrics["return_pct"],
        bet_rate=len(bets) / len(paid),
        **summarize(bets),
    )
    (output / "test.json").write_text(json.dumps(summary, indent=2))
    return summary, bets


def meets_target(candidate, reference):
    return (
        reference["stadium"] == 24
        and candidate["stadium"] != 24
        and candidate["log_loss"] <= reference["log_loss"]
        and candidate["top1"] >= reference["top1"]
        and candidate["bet_rate"] >= reference["bet_rate"]
        and candidate["return_pct"] is not None
        and candidate["return_pct"] >= reference["return_pct"]
    )


def replay_days(archive, stadium, root, days, *, include_program=False):
    """Exercise the service at historical cutoffs in a throwaway, isolated ledger."""
    from contextlib import closing
    from tempfile import TemporaryDirectory

    from boatrace_predictor.datasets.builder import build_race_dataset
    from boatrace_predictor.paper import ledger, service

    raw = read_snapshot(archive, stadium, sorted({d.year for d in days}))
    rows = []
    with TemporaryDirectory() as tmp, closing(ledger.connect(Path(tmp), stadium)) as db:
        for day in days:
            races = raw["races"].filter(pl.col("race_date") == day)
            tables = {
                name: table.filter(pl.col("race_id").is_in(races["id"].to_list()))
                if "race_id" in table.columns
                else table
                for name, table in raw.items()
            }
            tables["races"] = races
            built = build_race_dataset(
                tables, stadium_numbers=[stadium], include_labels=False, as_of_mode="strict"
            )
            for race in built.races.sort("race_number").iter_rows(named=True):
                cutoff = race["prediction_at_utc"]
                one = tables | {"races": races.filter(pl.col("id") == race["race_id"])}
                if cutoff:

                    def now(at=cutoff):
                        return at

                    service.process(db, root, one, now, include_program=include_program)
                    if service.process(db, root, one, now, include_program=include_program):
                        raise ValueError("duplicate forecast on restart")
                families = ["fixed", "quarterly"] + (["program"] if include_program else [])
                for family in families:
                    key = (str(day), race["race_number"], family)
                    row = db.execute(
                        "SELECT * FROM forecasts WHERE day=? AND number=? AND family=?", key
                    ).fetchone()
                    result = dict(
                        day=day,
                        number=race["race_number"],
                        family=family,
                        cutoff=cutoff,
                        top=None,
                        probability=None,
                        reason=None,
                    )
                    if row is None:
                        issue = db.execute(
                            "SELECT reason FROM issues WHERE day=? AND number=? AND family=?", key
                        ).fetchone()
                        result["reason"] = issue[0] if issue else "missing_deadline"
                    else:
                        source = json.loads(row["inputs"])
                        if source["mode"] != "strict" or source.get("stadium_number") != stadium:
                            raise ValueError("wrong forecast provenance")
                        selected = raw["source_fetches"].filter(
                            pl.col("id").is_in(source["fetch_ids"])
                        )
                        if (
                            len(selected) != len(source["fetch_ids"])
                            or not (
                                selected["available_at_utc"].is_not_null()
                                & (selected["available_at_utc"] <= cutoff)
                            ).all()
                        ):
                            raise ValueError("late fetch")
                        mean = ledger.mean_probabilities(json.loads(row["probabilities"]), family)
                        result["top"], result["probability"] = mean[0]
                    rows.append(result)
        if db.execute("SELECT count(*) FROM bets").fetchone()[0]:
            raise ValueError("unexpected purchase")
    return pl.DataFrame(rows, infer_schema_length=None)
