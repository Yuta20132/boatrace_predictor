"""Feature-flag enforcement. Enabled unimplemented groups must not pass silently."""

import pytest

from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.features.builder import build_features
from boatrace_predictor.features.registry import FeatureFlagError, resolve_feature_flags
from tests.fixtures.sample_tables import sample_tables

V001_FLAGS = {
    "basic": True,
    "racer": True,
    "racer_history": False,
    "course": False,
    "motor": True,
    "boat": True,
    "exhibition": True,
    "original_exhibition": False,
    "start_timing": False,
    "weather": True,
    "tide": False,
    "meeting": False,
    "relative": True,
    "interaction": False,
    "comment": False,
}


def test_v001_flags_resolve() -> None:
    resolved = resolve_feature_flags(V001_FLAGS)
    assert resolved["basic"] is True
    assert resolved["racer_history"] is False


def test_unknown_enabled_flag_fails() -> None:
    flags = dict(V001_FLAGS)
    flags["not_a_feature"] = True
    with pytest.raises(FeatureFlagError, match="unknown feature flags"):
        resolve_feature_flags(flags)


def test_implemented_history_flag_adds_columns_without_tables() -> None:
    flags = dict(V001_FLAGS)
    flags["racer_history"] = True
    result = build_features(
        build_race_dataset(sample_tables(), stadium_numbers=[24]).entries,
        flags,
    )
    assert "racer_win_rate_5" in result.feature_columns
    assert result.frame["racer_win_rate_5"].null_count() == result.frame.height


def test_disabled_planned_flags_do_not_add_columns() -> None:
    entries = build_race_dataset(sample_tables(), stadium_numbers=[24]).entries
    result = build_features(entries, V001_FLAGS)
    assert "racer_win_rate_5" not in result.feature_columns
    assert result.frame.height == entries.height
