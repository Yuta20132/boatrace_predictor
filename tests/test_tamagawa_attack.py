from datetime import date

import numpy as np
import polars as pl
import pytest

from boatrace_predictor.models.tamagawa_attack import Attack, form, redistribute


def test_prior_wins_are_not_attempts():
    raw = pl.DataFrame(
        [
            dict(
                stadium_number=i,
                race_id=i,
                race_date=date(2025, 1, i),
                entry_number=j,
                actual_course=j,
                racer_number=j + 100,
                place_code=[3, 2, 1, 4, 5, 6][j - 1],
                technique_label="まくり" if i == 1 else "まくり差し",
            )
            for i in range(1, 25)
            for j in range(1, 7)
        ]
    )
    rows = raw.filter(pl.col("race_id") == 3).with_columns(exhibition_course=pl.col("entry_number"))
    data, _ = form(rows, raw)
    assert data["own_n"].to_list() == [2] * 6
    assert data["own_ms"].to_list() == [0, 0, 1, 0, 0, 0]
    assert data["own_m"].to_list() == [0, 0, 1, 0, 0, 0]
    changed = raw.with_columns(
        technique_label=pl.when(pl.col("race_id") >= 3)
        .then(pl.lit("差し"))
        .otherwise(pl.col("technique_label"))
    )
    assert form(rows, changed)[0].equals(data)


def test_joint_redistribution():
    rng = np.random.default_rng(27)
    p = rng.dirichlet(np.ones(120), size=10)
    m, s = rng.uniform(0, 0.4, (2, 10, 6))
    win = rng.dirichlet(np.ones(4), size=10)[:, :3]
    share = rng.uniform(size=(10, 3))
    r, qm, qs = redistribute(p, m, s, win, share, 0, 0)
    for a, b in zip([r, qm, qs], [p, m, s], strict=True):
        np.testing.assert_allclose(a, b)
    r, qm, qs = redistribute(p, m, s, win, share, 1, 1)
    np.testing.assert_allclose(r.sum(1), 1)
    mass = r.reshape(-1, 6, 20).sum(2)
    np.testing.assert_allclose((mass * (qm + qs))[:, 2:5], win)
    np.testing.assert_allclose((mass * qs)[:, 2:5], win * share)
    assert (qm + qs <= 1).all()
    with pytest.raises(ValueError):
        redistribute(p, m, s, np.ones_like(win), share, 1, 1)


def test_two_stage_shapes():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(60, 3, 12))
    y = np.tile([1, 3, 4, 5], 15)
    model = Attack.fit(x, y, ["逃げ", "まくり", "まくり差し", "まくり"] * 15)
    win, share = model.predict(x)
    assert win.shape == share.shape == (60, 3)
    assert (win.sum(1) < 1).all() and ((share > 0) & (share < 1)).all()
