"""Feature-flag registry. Unknown or unimplemented enabled flags fail closed."""

from __future__ import annotations

IMPLEMENTED_FLAGS = frozenset(
    {
        "basic",
        "racer",
        "motor",
        "boat",
        "exhibition",
        "weather",
        "relative",
        "racer_history",
        "course",
        "original_exhibition",
        "start_timing",
        "tide",
        "meeting",
        "interaction",
        "comment",
    }
)

PLANNED_FLAGS = frozenset()

KNOWN_FLAGS = IMPLEMENTED_FLAGS | PLANNED_FLAGS


class FeatureFlagError(ValueError):
    """Raised when an experiment enables a flag the builder cannot honor."""


def resolve_feature_flags(flags: dict[str, bool]) -> dict[str, bool]:
    """Return a copy of flags after rejecting unknown or unimplemented enabled groups."""
    unknown = sorted(name for name in flags if name not in KNOWN_FLAGS)
    if unknown:
        raise FeatureFlagError(f"unknown feature flags: {unknown}")
    enabled_unimplemented = sorted(
        name for name, enabled in flags.items() if enabled and name in PLANNED_FLAGS
    )
    if enabled_unimplemented:
        raise FeatureFlagError(
            "enabled feature flags have no module yet: " + ", ".join(enabled_unimplemented)
        )
    return {name: bool(value) for name, value in flags.items()}


def uses_racer_history(flags: dict[str, bool]) -> bool:
    return flags.get("racer_history", False) or flags.get("course", False)
