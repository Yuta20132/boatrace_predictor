from datetime import date

import numpy as np
import polars as pl
import pytest

from boatrace_predictor.models.tamagawa_conditions import Calibration, design, environment


def sample():
    return pl.DataFrame(
        [
            dict(
                race_date=date(2025, 4, d),
                race_id=d * 10 + r,
                motor_number=boat + 6 * r,
                motor_top_2_percent=0 if d == 2 else 33,
                wind_speed_mps=2,
                wind_direction_number=5,
                water_temperature_c=19,
            )
            for d in range(1, 5)
            for r in range(6)
            for boat in range(6)
        ]
    )


def test_reset_known_only_next_day():
    raw = sample()
    env, resets = environment(raw)
    assert resets == [date(2025, 4, 2)]
    assert env["age"][:12].null_count() == 12
    assert env["age"][12] == 1 and env["avg_runs"][12] == 1
    assert env["tailwind_mps"][0] == 2
    altered = raw.with_columns(motor_top_2_percent=pl.lit(30))
    changed, _ = environment(altered)
    assert env.head(12).equals(changed.head(12))
    assert np.isfinite(design(changed)).all()


def test_conditional_correction_keeps_valid_probabilities():
    e, _ = environment(sample())
    p = np.random.default_rng(32).dirichlet(np.ones(120), size=len(e))
    m = Calibration.fit(p, e, p.argmax(1))
    q = m.predict(p, e)
    assert (q > 0).all()
    np.testing.assert_allclose(q.sum(1), 1)
    np.testing.assert_allclose(q[:2], m.predict(p[:2], e[:2]))
    np.testing.assert_allclose(Calibration(np.zeros_like(m.coef)).predict(p, e), p)
    with pytest.raises(ValueError):
        m.predict(p, e[:1])
