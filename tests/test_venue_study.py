from datetime import date

import numpy as np
import polars as pl
import pytest

from boatrace_predictor.feature_search import subsets
from boatrace_predictor.features.derived import DERIVED_LABELS
from boatrace_predictor.features.schema import selected_feature_columns
from boatrace_predictor.inference.predictor import TrifectaPredictor
from boatrace_predictor.paper import registry, strategy
from boatrace_predictor.training.trainer import train_finish_order_models
from boatrace_predictor.venue_study import (
    COMBOS,
    calibrate,
    conditional_probabilities,
    fit_powers,
    meets_target,
    rank_members,
)
from tests.integration.test_acceptance import TINY_PARAMS, _training_rows


def test_batch_predictor_matches_live_path():
    entries, features, columns = _training_rows()
    models = train_finish_order_models(entries, features, columns, TINY_PARAMS, 42)
    predictor = TrifectaPredictor(models)
    batch = features.head(18)
    actual = predictor.predict_batch(batch)
    expected = [
        [p.probability for p in predictor.predict_race(race)] for race in batch.iter_slices(6)
    ]
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    for bad in [batch.reverse(), batch.slice(1), batch.with_columns(race_id=pl.lit(1))]:
        with pytest.raises(ValueError):
            predictor.predict_batch(bad)


def test_grid_indices_and_blind_selection():
    assert registry.GRID == list(
        subsets(selected_feature_columns(strategy.FLAGS), list(DERIVED_LABELS), 255, 42)
    )
    with pytest.raises(ValueError, match="validation"):
        rank_members(pl.DataFrame(dict(split=["validation", "test"], trial=[0, 1])))
    reference = dict(stadium=24, log_loss=4, top1=0.09, bet_rate=0.04, return_pct=120)
    candidate = reference | {"stadium": 5}
    assert meets_target(candidate, reference)
    for k, v in [("log_loss", 4.1), ("top1", 0.08), ("bet_rate", 0.03), ("return_pct", 119)]:
        assert not meets_target(candidate | {k: v}, reference)


def test_calibration_uses_observed_prefix_and_validation_only():
    p = np.random.default_rng(42).dirichlet(np.ones(120), size=16)
    targets = p.argmax(axis=1)
    paid = pl.DataFrame(
        {
            "actual": [COMBOS[i] for i in targets],
            "split": "validation",
            "race_date": date(2025, 1, 1),
        }
    )
    np.testing.assert_allclose(calibrate(p, [1, 1, 1]), p)
    first, second, third = conditional_probabilities(p)
    # Check a nontrivial prefix, where the remaining candidates have different indices.
    np.testing.assert_allclose(
        first[:, 2] * second[:, 2, 3] * third[:, 2, 3, 1], p[:, COMBOS.index("3-5-2")]
    )
    scaled = calibrate(p, fit_powers([p, p.copy()], paid))
    np.testing.assert_allclose(scaled.sum(axis=1), 1)
    assert np.log(scaled[np.arange(16), targets]).mean() >= np.log(p.max(axis=1)).mean()
    for bad in (
        paid.with_columns(split=pl.lit("test")),
        paid.with_columns(race_date=registry.FIXED),
    ):
        with pytest.raises(ValueError, match="validation"):
            fit_powers([p], bad)


def test_venue_training_only_uses_past_months(tmp_path):
    entries, features, _ = _training_rows()
    parts, frames = [], []
    for i in range(49):
        day = date(2022 + i // 12, i % 12 + 1, 1)
        parts.append(
            entries.head(6).with_columns(
                stadium_number=pl.lit(5), race_date=pl.lit(day), race_id=pl.lit(i)
            )
        )
        frames.append(features.head(6).with_columns(race_id=pl.lit(i)))
    pl.concat(parts).write_parquet(tmp_path / "entries.parquet")
    pl.concat(frames).write_parquet(tmp_path / "features.parquet")
    with pytest.raises(ValueError, match="wrong archive"):
        registry.training_data(tmp_path, None, registry.FIXED, 24)
    e, f, v, w = registry.training_data(tmp_path, None, registry.FIXED, 5)
    assert e["race_date"].max() < v["race_date"].min() <= v["race_date"].max() < registry.FIXED
    assert set(f["race_id"]) == set(range(36))
    assert set(w["race_id"]) == set(range(36, 48))
    pl.concat(parts[1:]).write_parquet(tmp_path / "entries.parquet")
    with pytest.raises(ValueError, match="incomplete training months"):
        registry.training_data(tmp_path, None, registry.FIXED, 5)
