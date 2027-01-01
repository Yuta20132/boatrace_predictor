"""Tamagawa paper-only runner. No order submission or publishing."""

import argparse
import hashlib
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import polars as pl

from boatrace_predictor.config import Settings
from boatrace_predictor.database import open_readonly_engine
from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.inference.clock import utc_now
from boatrace_predictor.models.tamagawa import KEY
from boatrace_predictor.paper import ledger, service, tamagawa_history, tamagawa_models
from boatrace_predictor.repositories.snapshot import SnapshotRepository
from boatrace_predictor.venue_study import COMBOS

ROOT = Path("artifacts/tamagawa")
STATE = Path("ledger")
NAMES = ("A", "B", "C")


def record(db, race, version, source, outputs, clock):
    if set(outputs) != set(NAMES) or ledger.stadium_number(db) != 5 or race["stadium_number"] != 5:
        raise ValueError("expected three Tamagawa strategies")
    for dist, mask in outputs.values():
        if (
            dist.shape != (1, 120)
            or mask.shape != (1,)
            or not np.isfinite(dist).all()
            or (dist < 0).any()
            or not np.isclose(dist.sum(), 1)
        ):
            raise ValueError("invalid distribution")
    for name, (dist, mask) in outputs.items():
        ticket = COMBOS[dist[0].argmax()]
        decision = dict(ticket=ticket, decisions={name: "buy" if mask[0] else "skip"})
        probs = dict(zip(COMBOS, dist[0].tolist(), strict=True))
        if ledger.save(db, race, name, version, source, {name: probs}, decision, clock):
            logging.info("05 %sR %s", race["race_number"], decision)


def run_race(engine, db, tables, built, race, bundle, version, clock):
    service.check_current_state(tables, race, clock())
    frame, source = service.inputs(tables, built, race)
    entries = built.entries.filter(pl.col("race_id") == race["race_id"])
    with engine.connect() as conn:
        times, history, ids = tamagawa_history.build(conn, ROOT, bundle, race, entries)
    frame = frame.join(times, on=KEY, validate="1:1").sort("entry_number")
    source.update(features=frame.to_dicts(), extra_fetch_ids=ids, stadium_number=5)
    outputs = tamagawa_models.predict(bundle, frame, history)
    day = race["race_date"]
    latest = SnapshotRepository(engine).fetch_dataset_tables([5], day, day)
    service.check_current_state(latest, race, clock())
    record(db, race, version, source, outputs, clock)


def cycle(engine, db, bundle, version, clock=utc_now):
    day = (clock() + service.JST).date()
    ledger.settle(db, engine, clock())
    tables = SnapshotRepository(engine).fetch_dataset_tables([5], day, day)
    if tables["races"].is_empty():
        return
    built = build_race_dataset(
        tables,
        stadium_numbers=[5],
        prediction_minutes_before_deadline=5,
        include_labels=False,
        as_of_mode="strict",
    )
    for race in built.races.iter_rows(named=True):
        cutoff = race["prediction_at_utc"]
        if (cutoff and clock() < cutoff) or day != race["race_date"]:
            continue
        key = (str(day), race["race_number"])
        done = {
            row[0]
            for row in db.execute("SELECT family FROM forecasts WHERE day=? AND number=?", key)
        }
        if done == set(NAMES):
            continue
        try:
            if not cutoff or not race["closed_at_utc"]:
                raise ValueError("missing_deadline")
            if clock() >= race["closed_at_utc"]:
                raise ValueError("missed_deadline")
            run_race(engine, db, tables, built, race, bundle, version, clock)
        except Exception as exc:
            with db:
                for name in set(NAMES) - done:
                    changed = db.execute(
                        "INSERT OR IGNORE INTO issues VALUES(?,?,?,?,?)",
                        (*key, name, str(exc)[:300], clock().isoformat()),
                    )
                    if changed.rowcount:
                        logging.warning("05 %s %s %s", key, name, exc)
            if not isinstance(exc, ValueError):
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["serve", "once", "status", "health"])
    action = parser.parse_args().action
    pulse = STATE / "heartbeat"
    if action == "health":
        raise SystemExit(
            0 if pulse.exists() and 0 <= time.time() - pulse.stat().st_mtime < 210 else 1
        )
    logging.basicConfig(level=logging.INFO)
    db = ledger.connect(STATE, 5)
    if action == "status":
        print(ledger.summary(db))
        for row in db.execute(
            "SELECT day,family,count(*) FROM forecasts "
            "GROUP BY day,family ORDER BY day DESC LIMIT 15"
        ):
            print(tuple(row))
        for row in db.execute(
            "SELECT day,number,reason FROM issues "
            "GROUP BY day,number,reason ORDER BY day DESC LIMIT 12"
        ):
            print(tuple(row))
        return
    engine = open_readonly_engine(Settings())
    path = ROOT / "bundle.joblib"
    bundle = joblib.load(path)
    version = "nb36-" + hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    logging.info("Tamagawa paper A/B/C %s", version)
    while True:
        cycle(engine, db, bundle, version)
        if action == "once":
            return
        pulse.touch()
        time.sleep(30)


if __name__ == "__main__":
    main()
