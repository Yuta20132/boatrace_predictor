from datetime import date

import numpy as np
import polars as pl
import pytest

from boatrace_predictor.models.tamagawa import BASE, TIMES
from boatrace_predictor.models.tamagawa_escape import combine
from boatrace_predictor.models.tamagawa_follow import Follow
from boatrace_predictor.models.tamagawa_makurizashi import METHOD, blend, design, history


def test_history_prior_days_and_exact_technique():
    data = pl.DataFrame(
        [
            dict(
                stadium_number=i,
                race_id=i,
                entry_number=j,
                actual_course=j,
                racer_number=100 + j,
                race_date=date(2025, 1, i),
                technique_number=4,
                technique_label=METHOD,
                place_code=[2, 4, 1, 3, 5, 6][j - 1],
            )
            for i in range(1, 25)
            for j in range(1, 7)
        ]
    )
    extra = data.head(6).with_columns(
        race_id=pl.lit(88, dtype=pl.Int64),
        technique_label=pl.lit("まくり"),
        technique_number=pl.lit(3, dtype=pl.Int64),
    )
    query = data.filter(pl.col("race_id") == 3)
    raw = pl.concat([data, extra])
    ms, stats = history(query, raw)
    assert len(ms) == 144
    assert stats["one_n"].to_list() == [2, 0, 0, 0, 0, 0]
    assert stats["one_second"][0] == 2 and stats["outer_third"][3] == 2
    changed = raw.with_columns(
        place_code=pl.when(pl.col("race_date") >= date(2025, 1, 3))
        .then(pl.col("place_code").replace({2: 3, 3: 2}))
        .otherwise(pl.col("place_code"))
    )
    assert history(query, changed)[1].equals(stats)
    f = query.with_columns(**{k: pl.lit(1.0) for k in BASE + TIMES})
    x = design(f, stats, np.ones((1, 21)))
    p = np.full((1, 120), 1 / 120)
    rows = pl.DataFrame(dict(race_date=[date(2025, 1, 3)], split="validation", actual="3-1-4"))
    m = Follow.fit(p, x, rows, [METHOD], 20, technique=METHOD)
    assert m.conditional(p, x)[0][0, 2, 0] > 0.2
    with pytest.raises(ValueError):
        Follow.fit(p, x, rows, ["まくり"], 20, technique=METHOD)


def test_exclusive_mixture_preserves_base_and_winners():
    rng = np.random.default_rng(26)
    p = rng.dirichlet(np.ones(120), size=4)

    def conditional():
        return rng.dirichlet(np.ones(5), size=(4, 6)), rng.dirichlet(np.ones(4), size=(4, 6, 5))

    a, b = conditional(), conditional()
    q = rng.uniform(0, 0.5, size=(4, 6))
    np.testing.assert_allclose(blend(p, a, b, q, 0 * q), combine(p, a, q, 1, 1))
    r = blend(p, a, b, q, q)
    np.testing.assert_allclose(r.reshape(-1, 6, 20).sum(2), p.reshape(-1, 6, 20).sum(2))
    with pytest.raises(ValueError):
        blend(p, a, b, q, np.ones_like(q))
