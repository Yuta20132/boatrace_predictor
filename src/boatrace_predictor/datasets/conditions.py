"""Parse prediction-time race conditions used for eligibility."""

from __future__ import annotations

import json
from typing import Any


def parse_withdrawn_entries(value: Any) -> list[int]:
    """Return withdrawn boat numbers from a JSON array or already-parsed list."""
    if value is None:
        return []
    if isinstance(value, list):
        return [int(v) for v in value]
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    text = str(value).strip()
    if not text:
        return []
    parsed = json.loads(text)
    if parsed is None:
        return []
    if not isinstance(parsed, list):
        raise ValueError(f"withdrawn_entries must be a JSON array: {value!r}")
    return [int(v) for v in parsed]


def is_cancelled_condition(is_cancelled: Any, race_status: Any) -> bool:
    if is_cancelled is True or is_cancelled == 1:
        return True
    if race_status is None:
        return False
    return str(race_status).lower() in {"cancelled", "canceled", "中止"}
