"""As-of modes and evaluation kinds for dataset assembly."""

from __future__ import annotations

AS_OF_MODE_STRICT = "strict"
AS_OF_MODE_EXPLORATORY = "exploratory"
AS_OF_MODES = frozenset({AS_OF_MODE_STRICT, AS_OF_MODE_EXPLORATORY})

DATA_MODES = {"point_in_time": AS_OF_MODE_STRICT, "historical": AS_OF_MODE_EXPLORATORY}


def data_mode_name(mode: str) -> str:
    return next(name for name, value in DATA_MODES.items() if value == mode)


EVALUATION_RECONSTRUCTED = "reconstructed_pre_deadline"
EVALUATION_EXPLORATORY = "exploratory_bulk"


def normalize_as_of_mode(value: object | None) -> str:
    """Return a supported as-of mode. Missing values stay on the strict path."""
    if value is None:
        return AS_OF_MODE_STRICT
    mode = str(value).strip().lower()
    if not mode:
        return AS_OF_MODE_STRICT
    mode = DATA_MODES.get(mode, mode)
    if mode not in AS_OF_MODES:
        supported = ", ".join(sorted(AS_OF_MODES.union(DATA_MODES)))
        raise ValueError(f"Unsupported as-of mode {value!r}. Use one of: {supported}")
    return mode
