from datetime import date

import numpy as np
import polars as pl

from boatrace_predictor.models.tamagawa_makurizashi import METHOD
from boatrace_predictor.models.tamagawa_trailer import history, replace


def test_trailer_history_uses_previous_days_and_inside_second():
    rows = pl.DataFrame(
        [
            dict(
                race_id=i,
                stadium_number=i,
                entry_number=j,
                racer_number=100 + j,
                race_date=date(2025, 1, i),
                winning_course=3,
                actual_course=j,
                technique_label=METHOD,
                place_code=([2, 4, 1, 3, 5, 6] if i != 2 else [4, 5, 1, 3, 2, 6])[j - 1],
            )
            for i in range(1, 25)
            for j in range(1, 7)
        ]
    )
    q = rows.filter(pl.col("race_id") == 3)
    stats, _ = history(q, rows)
    assert stats["all_n"].to_list() == [0, 0, 0, 1, 1, 1]
    assert stats["near_hit"].to_list() == [0, 0, 0, 1, 0, 0]
    assert stats["far_n"].to_list() == [0, 0, 0, 0, 1, 1]
    changed = rows.with_columns(
        place_code=pl.when(pl.col("race_id") >= 3)
        .then(pl.col("place_code").replace({3: 5, 5: 3}))
        .otherwise(pl.col("place_code"))
    )
    assert history(q, changed)[0].equals(stats)


def test_reallocate_only_eligible_pairs():
    old = np.full((4, 4), 0.25)
    new = np.tile([0.1, 0.2, 0.3, 0.4], (4, 1))
    outer = np.array([[False, False, True, True]] * 2 + [[True] * 4, [False] * 4])
    inner = np.array([True, False, True, True])
    rank = replace(old, new, inner, outer, 1.0, rank_only=True)
    np.testing.assert_allclose(rank[0], [0.25, 0.25, 1.5 / 7, 2 / 7])
    mass = replace(old, new, inner, outer, 1.0, rank_only=False)
    np.testing.assert_allclose(mass[0], [0.15, 0.15, 0.3, 0.4])
    for result in (rank, mass):
        np.testing.assert_allclose(result[[1, 3]], old[[1, 3]])
        np.testing.assert_allclose(result[2], new[2])
        np.testing.assert_allclose(result.sum(-1), 1)
