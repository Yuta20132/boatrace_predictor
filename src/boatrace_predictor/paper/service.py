"""Poll one stadium, never substituting late inputs or sending orders."""

import logging
from datetime import timedelta

import polars as pl

from boatrace_predictor.datasets.asof import select_latest_as_of
from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.datasets.conditions import is_cancelled_condition, parse_withdrawn_entries
from boatrace_predictor.features.builder import build_features
from boatrace_predictor.inference.clock import utc_now
from boatrace_predictor.inference.fetch_ids import collect_race_fetch_ids
from boatrace_predictor.paper import OMURA, ledger, program, registry, strategy
from boatrace_predictor.repositories.snapshot import SnapshotRepository

log = logging.getLogger(__name__)
JST = timedelta(hours=9)


def inputs(tables, built, race, *, program_only=False):
    if not race["is_predictable"] or not race["inputs_known_before_deadline"]:
        raise ValueError(race["exclusion_reason"] or "unavailable")
    rid = race["race_id"]
    if program_only:
        tables = {k: v for k, v in tables.items() if k not in {"entry_previews", "race_weather"}}
    ids = collect_race_fetch_ids(tables, rid, as_of_mode="strict")
    if not ids:
        raise ValueError("no_fetches")
    frame = build_features(
        built.entries.filter(pl.col("race_id") == rid), strategy.FLAGS
    ).frame.sort("entry_number")
    if program_only:
        frame = frame.select("race_id", *program.COLUMNS)
        if (
            frame["entry_number"].to_list() != list(range(1, 7))
            or not frame["rank_number"].is_in([1, 2, 3, 4]).fill_null(False).all()
            or not frame["national_win_rate"].is_finite().fill_null(False).all()
        ):
            raise ValueError("incomplete_program")
    else:
        strategy.check_inputs(frame)
    return frame, dict(fetch_ids=ids, features=frame.to_dicts(), mode="strict")


def check_current_state(tables, race, now):
    # A post-cutoff change can veto a paper order, never supply prediction features.
    times = pl.DataFrame({"race_id": [race["race_id"]], "prediction_at_utc": [now]})
    for name in ("race_programs", "race_conditions", "race_results"):
        if name not in tables or tables[name].is_empty():
            continue
        latest = select_latest_as_of(tables[name], tables["source_fetches"], ["race_id"], times)
        if latest.is_empty():
            continue
        row = latest.row(0, named=True)
        if name == "race_results":
            raise ValueError("result_already_available")
        if name == "race_programs" and row["closed_at_utc"] != race["closed_at_utc"]:
            raise ValueError("deadline_changed")
        if name == "race_conditions" and (
            is_cancelled_condition(row.get("is_cancelled"), row.get("race_status"))
            or parse_withdrawn_entries(row.get("withdrawn_entries"))
        ):
            raise ValueError("cancelled_or_withdrawn")


def process(db, root, tables, clock=utc_now, *, include_program=False):
    if tables["races"].is_empty():
        return 0
    stadium = ledger.stadium_number(db)
    built = build_race_dataset(
        tables,
        stadium_numbers=[stadium],
        prediction_minutes_before_deadline=5,
        include_labels=False,
        as_of_mode="strict",
    )
    saved = 0
    for race in built.races.iter_rows(named=True):
        now = clock()
        day = race["race_date"]
        cutoff = race["prediction_at_utc"]
        deadline = race["closed_at_utc"]
        if day != (now + JST).date() or day < registry.FIXED or (cutoff and now < cutoff):
            continue
        families = [("fixed", registry.FIXED), ("quarterly", registry.quarter(day))]
        if include_program and stadium != OMURA:
            families.append(("program", registry.FIXED))
        for family, vintage in families:
            key = (str(day), race["race_number"], family)
            if db.execute(
                "SELECT id FROM forecasts WHERE day=? AND number=? AND family=?", key
            ).fetchone():
                continue
            try:
                if not cutoff or not deadline:
                    raise ValueError("missing_deadline")
                if clock() >= deadline:
                    raise ValueError("missed_deadline")
                check_current_state(tables, race, clock())
                frame, source = inputs(tables, built, race, program_only=family == "program")
                if family == "program":
                    version, model = program.load(root, stadium)
                    distributions = {
                        "program": {
                            f"{r.first}-{r.second}-{r.third}": r.probability
                            for r in model.predict_race(frame)
                        }
                    }
                else:
                    version, models = registry.load(root, vintage, stadium)
                    distributions = strategy.predict(models, frame)
                if stadium == OMURA:
                    tops = [
                        max(dist.items(), key=lambda pair: pair[1])
                        for dist in distributions.values()
                    ]
                    decision = strategy.decide(frame, tops, family)
                else:
                    # Simulated purchases for a new stadium stay in the research notebook.
                    decision = dict(ticket=None, blocked="prediction_only", decisions={})
                    source["stadium_number"] = stadium
                source["vintage"] = vintage.isoformat()
                if ledger.save(db, race, family, version, source, distributions, decision, clock):
                    saved += 1
                    log.info("paper %s %s", key, decision)
            except Exception as exc:
                reason = str(exc)[:300]
                with db:
                    changed = db.execute(
                        """INSERT INTO issues VALUES(?,?,?,?,?)
                      ON CONFLICT(day,number,family) DO UPDATE SET
                      reason=excluded.reason,last_seen=excluded.last_seen
                      WHERE issues.reason!=excluded.reason""",
                        (*key, reason, clock().isoformat()),
                    )
                    if changed.rowcount:
                        log.warning("skipped %s %s", key, reason)
    return saved


def cycle(db, engine, root, clock=utc_now, *, include_program=False):
    day = (clock() + JST).date()
    stadium = ledger.stadium_number(db)
    try:
        tables = SnapshotRepository(engine).fetch_dataset_tables([stadium], day, day)
        saved = process(db, root, tables, clock, include_program=include_program)
    finally:
        settled = ledger.settle(db, engine, clock())
    return dict(
        stadium_number=stadium,
        day=str(day),
        races=len(tables["races"]),
        saved=saved,
        settled=settled,
        pending=db.execute("SELECT count(*) FROM history WHERE settled IS NULL").fetchone()[0],
        issues=db.execute("SELECT count(*) FROM issues WHERE day=?", (str(day),)).fetchone()[0],
    )
