"""Feature generation shared by training and inference."""

from boatrace_predictor.features.builder import FeatureBuildResult, build_features, features_equal
from boatrace_predictor.features.registry import FeatureFlagError, resolve_feature_flags

__all__ = [
    "FeatureBuildResult",
    "FeatureFlagError",
    "build_features",
    "features_equal",
    "resolve_feature_flags",
]
