"""Replicate immutable paper forecasts. Collector reads use a separate read-only connection."""

import argparse
import hashlib
import json
import logging
import os
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
from sqlalchemy import create_engine, text

from boatrace_predictor.config import Settings
from boatrace_predictor.database import open_readonly_engine
from boatrace_predictor.inference.clock import utc_now
from boatrace_predictor.models.finish_order.trifecta import (
    TrifectaProbability,
    validate_trifecta_probs,
)
from boatrace_predictor.paper import strategy
from boatrace_predictor.paper.ledger import encode
from boatrace_predictor.paper.registry import MODELS

METRICS = {
    "entry_programs": {
        "rank_number": None,
        "national_win_rate": None,
        "motor_top_2_percent": "%",
        "boat_top_2_percent": "%",
        "average_st": "s",
    },
    "entry_previews": {"exhibition_time_sec": "s", "exhibition_course": None, "exhibition_st": "s"},
    "race_weather": {
        "wind_direction_number": None,
        "wind_speed_mps": "m/s",
        "wave_height_cm": "cm",
        "water_temperature_c": "°C",
    },
}
log = logging.getLogger(__name__)


def digest(value):
    return hashlib.sha256(encode(value).encode()).digest()


def distribution(models):
    if set(models) != set(map(str, MODELS)):
        raise ValueError("expected eight models")
    for probs in models.values():
        validate_trifecta_probs(
            [TrifectaProbability(*map(int, k.split("-")), p) for k, p in probs.items()]
        )
    return [
        dict(a=a, b=b, c=c, p=sum(m[f"{a}-{b}-{c}"] for m in models.values()) / 8)
        for a, b, c in sorted(tuple(map(int, k.split("-"))) for k in next(iter(models.values())))
    ]


def evidence(conn, row, inputs, cutoff):
    rid = row["race_id"]
    ids = inputs["fetch_ids"]
    features = inputs["features"]
    if (
        inputs["mode"] != "strict"
        or not ids
        or [e["entry_number"] for e in features] != list(range(1, 7))
        or any(e["race_id"] != rid for e in features)
    ):
        raise ValueError("invalid strict inputs")
    params = dict(rid=rid, cutoff=cutoff, day=row["day"], num=row["number"])
    if not conn.scalar(
        text("""SELECT 1 FROM races WHERE id=:rid AND stadium_number=24
        AND race_date=:day AND race_number=:num"""),
        params,
    ):
        raise ValueError("race identity mismatch")
    seen = set()
    result = []
    for table in ("race_programs", "race_conditions", *METRICS):
        phase = " AND x.phase='preview'" if table == "race_weather" else ""
        priority = ""
        if table == "entry_previews":
            priority = """CASE WHEN x.exhibition_course BETWEEN 1 AND 6
                AND x.exhibition_time_sec>0 AND x.exhibition_st IS NOT NULL
                THEN 1 ELSE 0 END DESC,"""
        rows = conn.execute(
            text(f"""SELECT x.*,f.available_at_utc FROM {table} x
          JOIN source_fetches f ON f.id=x.fetch_id
          WHERE x.race_id=:rid AND f.available_at_utc<=:cutoff {phase}
          ORDER BY {priority} f.available_at_utc DESC,x.fetch_id DESC"""),
            params,
        ).mappings()
        latest = {}
        for item in rows:
            latest.setdefault(item.get("entry_number"), item)
        seen.update(item["fetch_id"] for item in latest.values())
        if table == "race_programs":
            if str(latest[None]["closed_at_utc"]) != str(datetime.fromisoformat(row["deadline"])):
                raise ValueError("deadline mismatch")
        if table not in METRICS:
            continue
        for boat in features:
            lane = boat["entry_number"]
            item = latest[None if table == "race_weather" else lane]
            for metric, unit in METRICS[table].items():
                value = boat[metric]
                if value is None and item[metric] is None:
                    continue
                if value is None or item[metric] is None or float(item[metric]) != value:
                    raise ValueError(f"source mismatch {metric}")
                result.append(
                    dict(
                        eid=f"{lane}-{metric}",
                        metric=metric,
                        lane=lane,
                        value=encode(value),
                        unit=unit,
                        source=table,
                        fid=item["fetch_id"],
                        available=item["available_at_utc"],
                    )
                )
    if sorted(seen) != ids:
        raise ValueError("source fetch mismatch")
    return result


def publish(reader, writer, row, clock=utc_now):
    inputs, models, decision = (json.loads(row[k]) for k in ("inputs", "probabilities", "decision"))
    cutoff, saved, deadline = (
        datetime.fromisoformat(row[k]) for k in ("cutoff", "saved", "deadline")
    )
    if not cutoff <= saved < deadline or deadline - cutoff != timedelta(minutes=5):
        raise ValueError("invalid prediction window")
    probs = distribution(models)
    tops = [max(m.items(), key=lambda pair: pair[1]) for m in models.values()]
    if strategy.decide(pl.DataFrame(inputs["features"]), tops, row["family"]) != decision:
        raise ValueError("decision mismatch")
    stakes = {k: 100 for k, v in decision["decisions"].items() if v == "buy"}
    run = f"omura-{row['family']}-mean8-v1-{row['version']}"
    with reader.connect() as conn:
        facts = evidence(conn, row, inputs, cutoff)
    missing = sorted(
        f"{e['entry_number']}:{k}" for e in inputs["features"] for k, v in e.items() if v is None
    )
    fingerprint = digest(
        [
            1,
            row["deadline"],
            inputs,
            missing,
            [dict(f, available=str(f["available"])) for f in facts],
        ]
    )
    pid = digest([row["race_id"], run, row["cutoff"], fingerprint.hex()]).hex()
    checksum = digest([models, decision, stakes, row["saved"]])
    with writer.begin() as conn:
        existing = conn.scalar(
            text("SELECT payload_hash FROM paper_decisions WHERE prediction_id=:id"), {"id": pid}
        )
        if existing is not None:
            if existing != checksum:
                raise ValueError("conflicting forecast")
            return pid
        now = clock()
        if now < saved:
            raise ValueError("clock behind ledger")
        live = now < deadline
        conn.execute(
            text("""INSERT INTO prediction_sets
            (prediction_id,race_id,run_id,mode,prediction_at_utc,closed_at_utc,published_at_utc,
             input_hash,fetch_ids,missing,created_at_utc)
            VALUES (:id,:rid,:run,:mode,:cutoff,:deadline,:published,:hash,:ids,:missing,:now)"""),
            dict(
                id=pid,
                rid=row["race_id"],
                run=run,
                mode="live" if live else "replay",
                cutoff=cutoff,
                deadline=deadline,
                published=now if live else None,
                hash=fingerprint,
                ids=encode(inputs["fetch_ids"]),
                missing=encode(missing),
                now=now,
            ),
        )
        conn.execute(
            text("""INSERT INTO trifecta_predictions
           (prediction_id,first_entry,second_entry,third_entry,probability)
           VALUES (:id,:a,:b,:c,:p)"""),
            [dict(id=pid, **p) for p in probs],
        )
        conn.execute(
            text("""INSERT INTO prediction_evidence
           (prediction_id,evidence_id,metric,entry_number,value,unit,source_table,
            fetch_id,available_at_utc)
           VALUES (:id,:eid,:metric,:lane,:value,:unit,:source,:fid,:available)"""),
            [dict(id=pid, **f) for f in facts],
        )
        conn.execute(
            text("""INSERT INTO paper_decisions
           (prediction_id,family,saved_at_utc,model_probabilities,decision,stakes_yen,payload_hash)
           VALUES (:id,:family,:saved,:models,:decision,:stakes,:checksum)"""),
            dict(
                id=pid,
                family=row["family"],
                saved=saved,
                models=row["probabilities"],
                decision=row["decision"],
                stakes=encode(stakes),
                checksum=checksum,
            ),
        )
        if live and clock() >= deadline:
            raise ValueError("deadline elapsed during publication")
    log.info("published %s %s", "live" if live else "replay", pid)
    return pid


def sync(db, reader, writer, done):
    failed = 0
    for ref in db.execute("SELECT id FROM forecasts ORDER BY id DESC").fetchall():
        key = ref[0]
        if key in done:
            continue
        try:
            row = db.execute("SELECT * FROM forecasts WHERE id=?", (key,)).fetchone()
            done[key] = publish(reader, writer, row)
        except Exception as exc:
            log.error(
                "forecast %s: %s", key, str(exc) if type(exc) is ValueError else type(exc).__name__
            )
            failed += 1
    for r in db.execute("SELECT * FROM results").fetchall():
        key = r["forecast"]
        if key not in done or ("settled", key) in done:
            continue
        pid = done[key]
        with writer.begin() as conn:
            if not conn.scalar(
                text("SELECT 1 FROM paper_settlements WHERE prediction_id=:id"), dict(id=pid)
            ):
                conn.execute(
                    text("""INSERT INTO paper_settlements
                   (prediction_id,fetch_id,settled_at_utc,outcome,returned_per_bet_yen)
                   VALUES (:id,:fid,:at,:outcome,:amount)"""),
                    dict(
                        id=pid,
                        fid=r["fetch_id"],
                        at=datetime.fromisoformat(r["settled"]),
                        outcome=r["outcome"],
                        amount=r["returned"],
                    ),
                )
        done["settled", key] = pid
    return failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["once", "serve", "health"])
    args = parser.parse_args()
    pulse = Path("/tmp/publication.ok")
    if args.action == "health":
        raise SystemExit(
            0 if pulse.exists() and 0 <= time.time() - pulse.stat().st_mtime < 90 else 1
        )
    logging.basicConfig(level=logging.INFO)
    settings = Settings()
    reader = open_readonly_engine(settings)
    url = settings.build_database_url().set(
        username=os.environ["PUBLISH_USER"], password=os.environ["PUBLISH_PASSWORD"]
    )
    if url.username == settings.db_user or not url.password:
        raise ValueError("separate publisher credentials required")
    writer = create_engine(
        url,
        pool_pre_ping=True,
        hide_parameters=True,
        connect_args=dict(connect_timeout=5, read_timeout=15, write_timeout=15),
    )
    done = {}
    with closing(sqlite3.connect("file:artifacts/paper/paper.sqlite3?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        while True:
            try:
                failed = sync(db, reader, writer, done)
                with writer.connect() as conn:
                    conn.execute(text("SELECT 1 FROM prediction_sets LIMIT 1"))
                if not failed:
                    pulse.touch()
            except Exception as exc:
                log.error("publisher: %s", type(exc).__name__)
                failed = 1
            if args.action == "once":
                raise SystemExit(int(bool(failed)))
            time.sleep(10)


if __name__ == "__main__":
    main()
