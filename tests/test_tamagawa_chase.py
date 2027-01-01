from datetime import date

import numpy as np
import polars as pl
import pytest

from boatrace_predictor.models.tamagawa_chase import design, makuri_rows, prior_form


def test_chase_prior_dates_roles_and_pair():
    raw = pl.DataFrame(
        [
            dict(
                stadium_number=v,
                race_id=v,
                race_date=date(2025, 1, v),
                racer_number=100 + b,
                entry_number=b,
                technique_label="まくり",
                technique_number=3,
                place_code=[4, 5, 6, 1, 2, 3][b - 1],
                actual_course=b,
            )
            for v in range(1, 25)
            for b in range(1, 7)
        ]
    )
    rows = makuri_rows(raw)
    query = raw.filter(pl.col("stadium_number") == 3).with_columns(
        exhibition_course=pl.col("entry_number")
    )
    a = prior_form(query, rows)
    assert a["inside_n"].to_list() == [2, 2, 2, 0, 0, 0]
    assert a["chase_n"].to_list() == [0, 0, 0, 0, 2, 2]
    assert a["chase_p2"][4] == 2 and a["chase_p3"][5] == 2
    assert a["four_pair"].to_list() == [0, 0, 0, 2, 2, 2]
    assert a["player_pair"][4] == 2
    changed = raw.with_columns(
        place_code=pl.when(pl.col("race_id") >= 3)
        .then(pl.col("place_code").replace({2: 4, 4: 2}))
        .otherwise(pl.col("place_code"))
    )
    assert prior_form(query, makuri_rows(changed)).equals(a)
    s, t = design(query, a, "four")
    assert not s[:, [0, 1, 2, 4, 5]].any()
    assert s[:, 3].any() and t[:, 3].any()
    assert not design(query, a, "chase")[0][:, 5].any()
    assert not design(query, a, "inside")[0][:, 0].any()
    assert np.isfinite(design(query, a, "all")[1]).all()
    assert not len(makuri_rows(raw.with_columns(technique_label=pl.lit("まくり差し"))))
    with pytest.raises(ValueError):
        makuri_rows(pl.concat([raw, raw.head(1)]))
