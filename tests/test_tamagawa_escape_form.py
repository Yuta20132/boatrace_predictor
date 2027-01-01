from datetime import date

import numpy as np
import polars as pl
import pytest

from boatrace_predictor.models.tamagawa_escape_form import (
    apply_escape,
    escape_rates,
    escape_results,
)


def test_only_recorded_escapes_before_today():
    results = pl.DataFrame(
        [
            dict(
                stadium_number=v,
                race_id=r,
                race_date=date(2025, 1, day),
                entry_number=e,
                actual_course=e,
                racer_number=e,
                place_code=e,
                technique_label=label,
                technique_number=None,
            )
            for v, r, day, label in [(v, v, 1, "逃げ") for v in range(1, 25)]
            + [(5, 25, 2, "差し"), (5, 26, 2, "逃げ抜き"), (5, 27, 3, "逃げ")]
            for e in range(1, 7)
        ]
    ).with_columns(pl.col("technique_number").cast(pl.Int64))
    esc = escape_results(results)
    assert len(esc) == 25 * 6
    query = results.filter(pl.col("stadium_number") == 5).select(
        "race_id",
        "entry_number",
        "race_date",
        "racer_number",
        exhibition_course="entry_number",
        finish_place="place_code",
        is_trainable=pl.lit(True),
    )
    rates = escape_rates(query, esc).filter(pl.col("entry_number") == 2)
    assert rates["personal_n"].to_list() == [0, 1, 1, 1]
    assert rates["away_2"].to_list() == [0, 23, 23, 23]
    assert rates["away_3"].sum() == 0
    assert len(escape_results(results.with_columns(place_code=pl.lit(2)))) == 0
    with pytest.raises(ValueError):
        escape_results(pl.concat([results, results.head(1)]))


def test_escape_weight_and_stages():
    rng = np.random.default_rng(12)
    p, q = rng.dirichlet(np.ones(120), size=(2, 10))
    w = rng.uniform(size=(10, 6))
    np.testing.assert_allclose(apply_escape(p, q, w * 0, "both"), p)
    np.testing.assert_allclose(
        apply_escape(p, q, w, "third").reshape(-1, 30, 4).sum(2), p.reshape(-1, 30, 4).sum(2)
    )
    np.testing.assert_allclose(
        apply_escape(p, q, w, "both").reshape(-1, 6, 20).sum(2), p.reshape(-1, 6, 20).sum(2)
    )
