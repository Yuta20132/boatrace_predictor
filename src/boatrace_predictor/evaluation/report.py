"""Write a simple evaluation report. Fixture scores are not real accuracy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_evaluation_report(metrics: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    log_loss = metrics.get("log_loss")
    race_count = metrics.get("race_count")
    html = (
        "<html><body>"
        "<h1>Evaluation report</h1>"
        f"<p>races={race_count}</p>"
        f"<p>log_loss={log_loss}</p>"
        "<p>These figures are wiring checks unless they come from a real labeled period.</p>"
        f"<pre>{json.dumps(metrics, ensure_ascii=False, indent=2, default=str)}</pre>"
        "</body></html>"
    )
    path.write_text(html, encoding="utf-8")
    return path
