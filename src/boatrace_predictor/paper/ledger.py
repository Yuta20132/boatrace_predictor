"""Local paper-only ledger. No collector writes."""

import json
import sqlite3
from datetime import datetime

from sqlalchemy import text

from boatrace_predictor.datasets.conditions import parse_withdrawn_entries
from boatrace_predictor.repositories.odds import parse_trifecta_combination

SCHEMA = """
PRAGMA foreign_keys=ON;
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS forecasts(
 id INTEGER PRIMARY KEY, race_id INTEGER NOT NULL, day TEXT NOT NULL, number INTEGER NOT NULL,
 family TEXT NOT NULL, version TEXT NOT NULL, cutoff TEXT NOT NULL, deadline TEXT NOT NULL,
 saved TEXT NOT NULL CHECK(cutoff<=saved AND saved<deadline),
 inputs TEXT NOT NULL, probabilities TEXT NOT NULL, decision TEXT NOT NULL,
 UNIQUE(day,number,family));
CREATE TABLE IF NOT EXISTS bets(
 forecast INTEGER NOT NULL REFERENCES forecasts(id), strategy TEXT NOT NULL,
 ticket TEXT NOT NULL, stake INTEGER NOT NULL CHECK(stake=100),
 PRIMARY KEY(forecast,strategy));
CREATE TABLE IF NOT EXISTS results(
 forecast INTEGER PRIMARY KEY REFERENCES forecasts(id), fetch_id INTEGER NOT NULL,
 settled TEXT NOT NULL, outcome TEXT NOT NULL, returned INTEGER NOT NULL CHECK(returned>=0),
 evidence TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS issues(
 day TEXT, number INTEGER, family TEXT, reason TEXT, last_seen TEXT,
 PRIMARY KEY(day,number,family));
CREATE VIEW IF NOT EXISTS history AS SELECT f.day,f.number,f.family,f.version,f.cutoff,f.saved,
 b.strategy,b.ticket,b.stake,r.outcome,r.returned,r.returned-b.stake AS net,r.settled
 FROM forecasts f JOIN bets b ON b.forecast=f.id LEFT JOIN results r ON r.forecast=f.id;
"""


def connect(root):
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "paper.sqlite3", timeout=10)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    for table in ("forecasts", "bets", "results"):
        for action in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS protect_{table}_{action}
                BEFORE {action} ON {table} BEGIN SELECT RAISE(ABORT,'append only'); END""")
    return db


def encode(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def save(db, race, family, version, inputs, distributions, decision, clock):
    key = (str(race["race_date"]), race["race_number"], family)
    cutoff, deadline = race["prediction_at_utc"], race["closed_at_utc"]
    payload = encode(inputs), encode(distributions), encode(decision)
    with db:
        db.execute("BEGIN IMMEDIATE")
        now = clock()
        if not cutoff <= now < deadline:
            raise ValueError("outside_window")
        cur = db.execute(
            """INSERT INTO forecasts
        (race_id,day,number,family,version,cutoff,deadline,saved,inputs,probabilities,decision)
        VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(day,number,family) DO NOTHING""",
            (
                race["race_id"],
                *key,
                version,
                cutoff.isoformat(),
                deadline.isoformat(),
                now.isoformat(),
                *payload,
            ),
        )
        if not cur.rowcount:
            return False
        for strategy, action in decision["decisions"].items():
            if action == "buy":
                db.execute(
                    "INSERT INTO bets VALUES (?,?,?,100)",
                    (cur.lastrowid, strategy, decision["ticket"]),
                )
        db.execute("DELETE FROM issues WHERE day=? AND number=? AND family=?", key)
        if clock() >= deadline:
            raise ValueError("missed_deadline")
    return True


RESULT_QUERY = text("""
SELECT rr.fetch_id,rr.result_status,rr.refund_entries,p.combination,p.amount_yen
FROM races r JOIN race_results rr ON rr.race_id=r.id
JOIN source_fetches f ON rr.fetch_id=f.id
LEFT JOIN payouts p ON p.race_id=rr.race_id AND p.fetch_id=rr.fetch_id AND p.bet_type='trifecta'
WHERE r.stadium_number=24 AND r.race_date=:day AND r.race_number=:number
AND r.id=:race_id AND f.available_at_utc<=:now
ORDER BY f.available_at_utc DESC,rr.fetch_id DESC
""")


def resolve(ticket, rows):
    if not rows:
        return None
    first = rows[0]
    status = first["result_status"]
    if status in ("cancelled", "canceled", "void"):
        return "refund", 100
    if status not in ("finished", "confirmed", None, ""):
        return None
    try:
        refund = set(parse_withdrawn_entries(first["refund_entries"]))
    except (TypeError, ValueError):
        return None
    if not refund.issubset(range(1, 7)):
        return None
    if refund.intersection(map(int, ticket.split("-"))):
        return "refund", 100
    prizes = {}
    for row in rows:
        boats = parse_trifecta_combination(row["combination"])
        value = row["amount_yen"]
        if not boats or not value or int(value) <= 0 or refund.intersection(boats):
            return None
        combo = "-".join(map(str, boats))
        if combo in prizes:
            return None
        prizes[combo] = int(value)
    if ticket in prizes:
        return "hit", prizes[ticket]
    return "miss", 0


def settle(db, engine, now: datetime):
    pending = db.execute(
        """SELECT DISTINCT f.id,f.day,f.number,f.race_id,b.ticket
        FROM forecasts f JOIN bets b ON b.forecast=f.id
        LEFT JOIN results r ON r.forecast=f.id WHERE r.forecast IS NULL AND f.deadline<=?
        ORDER BY f.day DESC,f.number DESC""",
        (now.isoformat(),),
    ).fetchall()
    count = 0
    if not pending:
        return count
    with engine.connect() as conn:
        for bet in pending:
            data = (
                conn.execute(RESULT_QUERY, dict(bet) | {"now": now.isoformat(sep=" ")})
                .mappings()
                .all()
            )
            if not data:
                continue
            fid = data[0]["fetch_id"]
            rows = [dict(r) for r in data if r["fetch_id"] == fid]
            result = resolve(bet["ticket"], rows)
            if result is None:
                continue
            with db:
                count += db.execute(
                    """INSERT INTO results VALUES (?,?,?,?,?,?)
                   ON CONFLICT(forecast) DO NOTHING""",
                    (bet["id"], fid, now.isoformat(), *result, json.dumps(rows, default=str)),
                ).rowcount
    return count


def summary(db):
    return [
        dict(r)
        for r in db.execute("""SELECT strategy,count(*) bets,
      count(*)-count(returned) pending, coalesce(sum(outcome='hit'),0) hits,
      sum(net) net_yen,round(1.0*sum(returned)/count(returned),2) roi_pct
      FROM history GROUP BY strategy""")
    ]
