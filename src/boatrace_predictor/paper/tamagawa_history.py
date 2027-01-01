"""Combine the frozen national archive with observations available at the race cutoff."""

from datetime import date
from zipfile import ZipFile

import polars as pl
from sqlalchemy import text

from boatrace_predictor.models import (
    tamagawa_attack,
    tamagawa_autumn,
    tamagawa_makurizashi,
    tamagawa_pairing,
    tamagawa_service,
    tamagawa_water,
)
from boatrace_predictor.models.tamagawa import KEY, TIMES
from boatrace_predictor.models.tamagawa_chase import _prior
from boatrace_predictor.models.tamagawa_escape_form import escape_rates, escape_results
from boatrace_predictor.models.tamagawa_recent import recent_form

END = date(2026, 12, 30)
DAY = "race_date"
VENUE = "stadium_number"
TEMP = "water_temperature_c"


def read_archive(root, name, tag=""):
    with ZipFile(root / f"{name}24_202201_20261230.zip") as z:
        return pl.concat(
            [pl.read_parquet(z.read(k)) for k in z.namelist() if k.startswith(tag)],
            how="vertical_relaxed",
        )


def latest(conn, race, table, columns, *, local=False, boats=True):
    # All identifiers below come from module constants. A result never enters today's history.
    day = race[DAY]
    end = day if local and table != "entry_results" else date.fromordinal(day.toordinal() - 1)
    conditions = "AND r.stadium_number=5" if local else ""
    if table == "race_weather":
        conditions += " AND e.phase='preview'"
    if table == "original_exhibitions":
        conditions += " AND e.turn_time_sec>0"
        if local:
            conditions += " AND e.straight_time_sec>0 AND e.lap_time_sec>0"
    if table == "entry_previews":
        conditions += " AND e.exhibition_time_sec>0 AND e.exhibition_course BETWEEN 1 AND 6"
        conditions += " AND e.exhibition_st IS NOT NULL"
    extra = "e.entry_number," if boats else ""
    query = text(f"""
      SELECT * FROM (
        SELECT r.stadium_number,r.race_date,r.race_number,r.meeting_id,e.race_id,{extra}
          e.fetch_id,{columns},ROW_NUMBER() OVER (
              PARTITION BY {extra}e.race_id ORDER BY f.available_at_utc DESC,e.fetch_id DESC
          ) AS seq
        FROM races r JOIN {table} e ON r.id=e.race_id
        JOIN source_fetches f ON f.id=e.fetch_id
        WHERE r.race_date BETWEEN :start AND :end
          AND f.available_at_utc<=:cutoff AND f.fetched_at_utc<=:cutoff {conditions}
      ) ranked WHERE seq=1""")
    result = conn.execute(
        query, dict(start=min(day, date(2026, 12, 31)), end=end, cutoff=race["prediction_at_utc"])
    )
    return pl.DataFrame(
        result.fetchall(), schema=list(result.keys()), orient="row", infer_schema_length=None
    )


def append(base, rows):
    if rows.is_empty():
        return base
    return pl.concat([base, rows.select(base.columns).cast(base.schema)])


def inputs(conn, race, entries):
    original = latest(
        conn,
        race,
        "original_exhibitions",
        "e.lap_time_sec,e.turn_time_sec,e.straight_time_sec",
        local=True,
    )
    preview = latest(
        conn,
        race,
        "entry_previews",
        "e.parts_changed_count,e.propeller_changed,e.exhibition_time_sec,e.exhibition_course",
        local=True,
    )
    ids = {}
    for label, rows in [("original", original), ("preview", preview)]:
        selected = rows.filter(pl.col("race_id") == race["race_id"])
        if sorted(selected["entry_number"]) != list(range(1, 7)):
            raise ValueError("incomplete_" + label)
        ids[label] = selected.sort("entry_number")["fetch_id"].to_list()
    current = (
        entries.join(original.select(*KEY, *TIMES, "meeting_id"), on=KEY, validate="1:1")
        .join(
            preview.select(*KEY, "parts_changed_count", "propeller_changed"), on=KEY, validate="1:1"
        )
        .with_columns(is_trainable=pl.lit(False), finish_place=pl.lit(None, dtype=pl.Int64))
        .sort(KEY)
    )
    return current, ids, original, preview


def build(conn, root, bundle, race, entries):
    current, ids, original, preview = inputs(conn, race, entries)
    day = race[DAY]
    before = pl.col(DAY) < day
    raw = read_archive(root, "escape").filter(before)
    starts = read_archive(root, "recent").filter(before)
    weather = read_archive(root, "water", "temp").filter(before)
    turn = read_archive(root, "water", "turn").filter(before)
    local = pl.read_parquet(root / "local36.parquet").filter(before)
    columns = [
        *KEY,
        DAY,
        "race_number",
        VENUE,
        "racer_number",
        "motor_number",
        "day_number",
        "meeting_id",
        "finish_place",
        "is_trainable",
        "exhibition_course",
        TEMP,
        *TIMES,
        "parts_changed_count",
        "propeller_changed",
        "exhibition_time_sec",
    ]
    local = local.select(columns)
    if day > END:
        results = latest(
            conn, race, "entry_results", "e.racer_number,e.actual_course,e.place_code,e.actual_st"
        )
        methods = latest(
            conn, race, "race_results", "e.technique_label,e.technique_number", boats=False
        )
        temperatures = latest(conn, race, "race_weather", "e.water_temperature_c", boats=False)
        turns = latest(conn, race, "original_exhibitions", "e.turn_time_sec")
        weather = append(weather, temperatures)
        turn = append(turn, turns)
        programs = latest(conn, race, "entry_programs", "e.racer_number,e.motor_number", local=True)
        days = latest(conn, race, "race_programs", "e.day_number", local=True, boats=False)
        if len(results):
            starts = append(starts, results)
            if len(methods):
                raw = append(
                    raw,
                    results.join(
                        methods.select("race_id", "technique_label", "technique_number"),
                        on="race_id",
                    ),
                )
        if len(programs):
            # Earlier same-day assignments can signal a switch. Never ingest today's outcomes.
            prior = programs.filter(
                before | ((pl.col(DAY) == day) & (pl.col("race_number") < race["race_number"]))
            )
            for rows, cols in [
                (days, ["day_number"]),
                (temperatures, [TEMP]),
                (results, ["place_code"]),
                (original, TIMES),
                (
                    preview,
                    [
                        "exhibition_time_sec",
                        "exhibition_course",
                        "parts_changed_count",
                        "propeller_changed",
                    ],
                ),
            ]:
                on = KEY if "entry_number" in rows.columns else ["race_id"]
                if len(rows):
                    prior = prior.join(rows.select(*on, *cols), on=on, how="left", validate="m:1")
                else:
                    prior = prior.with_columns(*[pl.lit(None).alias(k) for k in cols])
            local = append(
                local,
                prior.with_columns(
                    finish_place=pl.col("place_code"),
                    is_trainable=pl.col("place_code").is_not_null(),
                ),
            )
    work = append(local, current)
    weather = append(weather, current.head(1).with_columns(fetch_id=pl.lit(0)))
    comparisons = pl.read_parquet(root / "comparisons.parquet").filter(before)
    adj = _prior(
        work.select(*KEY, DAY, "racer_number"), comparisons, ["racer_number"], ["gain", "n"], "adj_"
    )
    adj = adj.with_columns(ability=pl.col("adj_gain") / (pl.col("adj_n") + 10))
    resets, known = bundle["resets"], bundle["known"]
    ms, rates = tamagawa_makurizashi.history(current, raw)
    cols = [*KEY, DAY, "racer_number", "finish_place", "is_trainable", "exhibition_course"]
    history = dict(
        ms=ms,
        rates=rates,
        player=tamagawa_attack.form(current, raw)[0],
        recent=recent_form(current, starts),
        es=escape_rates(work.select(cols), escape_results(raw)),
        thermal_stats=tamagawa_water.history(current, raw, weather, turn),
        stats33=tamagawa_autumn.motors(work, resets),
        motor35=tamagawa_service.history(work, resets, known),
        stats36=tamagawa_pairing.history(work, adj, resets, known),
    )
    return current.select(*KEY, *TIMES).cast({k: pl.Float64 for k in TIMES}), history, ids
