"""Convert SQL result rows into Polars frames with stable empty schemas."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import polars as pl
from sqlalchemy import bindparam, text
from sqlalchemy.engine import Engine


def _cast_expr(name: str, dtype: pl.DataType, frame: pl.DataFrame) -> pl.Expr:
    if name not in frame.columns:
        return pl.lit(None).cast(dtype).alias(name)
    current = frame.schema[name]
    expr = pl.col(name)
    if dtype == pl.Date:
        if current == pl.Date:
            return expr
        return expr.cast(pl.String, strict=False).str.to_date(strict=False)
    if dtype == pl.Datetime:
        if current == pl.Datetime:
            return expr
        return expr.cast(pl.String, strict=False).str.to_datetime(strict=False)
    return expr.cast(dtype, strict=False)


def rows_to_frame(
    rows: Sequence[Mapping[str, Any]], schema: dict[str, pl.DataType]
) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame(schema=schema)
    normalized = []
    for row in rows:
        item = dict(row)
        for key, value in list(item.items()):
            if isinstance(value, (bytes, bytearray)):
                item[key] = value.decode("utf-8")
            elif isinstance(value, (list, dict)):
                item[key] = str(value)
        normalized.append(item)
    # Scan every row so mixed NULL / string columns such as race_results.remarks
    # are not inferred from the leading NULL-only sample.
    frame = pl.DataFrame(normalized, infer_schema_length=None)
    casts = [_cast_expr(name, dtype, frame) for name, dtype in schema.items()]
    return frame.with_columns(casts).select(list(schema))


def fetch_frame(
    engine: Engine,
    sql: str,
    schema: dict[str, pl.DataType],
    params: dict[str, Any] | None = None,
    expanding: Sequence[str] = (),
) -> pl.DataFrame:
    query = text(sql)
    if expanding:
        query = query.bindparams(*[bindparam(name, expanding=True) for name in expanding])
    with engine.connect() as conn:
        rows = conn.execute(query, params or {}).mappings().all()
    return rows_to_frame(rows, schema)
