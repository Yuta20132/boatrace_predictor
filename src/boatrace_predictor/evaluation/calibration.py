"""Calibration plots from predicted probabilities and hit flags."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from boatrace_predictor.evaluation.metrics import calibration_table


def write_calibration_plot(
    predicted: list[float],
    hits: list[int],
    path: Path,
    n_bins: int = 10,
) -> Path:
    table = calibration_table(predicted, hits, n_bins=n_bins)
    path.parent.mkdir(parents=True, exist_ok=True)
    xs = [float(row["mean_probability"]) for row in table]
    ys = [float(row["hit_rate"]) for row in table]
    fig, axis = plt.subplots(figsize=(5, 5))
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.plot(xs, ys, marker="o")
    axis.set_xlabel("mean predicted probability")
    axis.set_ylabel("hit rate")
    axis.set_title("Calibration (fixture or synthetic)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
