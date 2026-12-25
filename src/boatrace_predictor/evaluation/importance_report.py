"""Compare gain shares within each saved LightGBM finish-order model."""

from pathlib import Path

import polars as pl

from boatrace_predictor.evaluation.feature_importance import feature_importance_rows
from boatrace_predictor.features.derived import DERIVED_LABELS
from boatrace_predictor.training.trainer import load_finish_order_models

LABELS = {
    **DERIVED_LABELS,
    "entry_number": "艇番",
    "rank_number": "選手級別",
    "age": "年齢",
    "weight_kg": "体重",
    "flying_count": "フライング回数",
    "late_count": "出遅れ回数",
    "average_st": "平均ST",
    "national_win_rate": "全国勝率",
    "local_win_rate": "当地勝率",
    "exhibition_course": "展示コース",
    "exhibition_st": "展示ST",
    "exhibition_time_sec": "展示タイム",
    "wind_speed_mps": "風速",
    "wind_direction_number": "風向番号",
    "wave_height_cm": "波高",
    "water_temperature_c": "水温",
    "tailwind_mps": "追い風成分",
    "crosswind_mps": "横風成分",
    "course_win_rate": "コース別1着率",
    "course_top2_rate": "コース別2連率",
    "motor_top2_rate_20": "モーター直近20走の2連率",
    "motor_adjusted_top2_20": "モーター直近20走の補正2連率",
    "predicted_st": "予測本番ST",
    "racer_top2_rate_20": "選手直近20走の2連率",
    "best_rival_win_rate_diff": "相手の最高勝率との差",
    "conditioned_first": "1着と仮定した艇番",
    "conditioned_second": "2着と仮定した艇番",
    **{f"racer_win_rate_{n}": f"選手直近{n}走の1着率" for n in (5, 20, 50)},
    **{
        f"{key}_top_{n}_percent": f"{name}{n}連率"
        for key, name in (
            ("national", "全国"),
            ("local", "当地"),
            ("boat", "ボート"),
            ("motor", "モーター"),
        )
        for n in (2, 3)
    },
    **{
        f"{side}_{key}_diff": f"{name}の{label}との差"
        for side, name in (("inner", "内隣艇"), ("outer", "外隣艇"))
        for key, label in (
            ("average_st", "平均ST"),
            ("exhibition_st", "展示ST"),
            ("win_rate", "勝率"),
        )
    },
}


def feature_label(name: str) -> str:
    for suffix, label in (
        ("_rank", "順位"),
        ("_diff_mean", "平均との差"),
        ("_diff_best", "最良値との差"),
    ):
        base = name.removesuffix(suffix)
        if base != name and base in LABELS:
            return f"{LABELS[base]}（{label}）"
    return LABELS.get(name, name)


def importance_report(run: Path) -> pl.DataFrame:
    models = load_finish_order_models(run / "models")
    rows = feature_importance_rows(models)
    splits = [
        count
        for stage in (models.first, models.second, models.third)
        for count in stage.model.booster.feature_importance(importance_type="split")
    ]
    total = pl.col("gain").sum().over("stage")
    return (
        pl.DataFrame(rows)
        .with_columns(
            label=pl.Series([feature_label(str(row["feature"])) for row in rows]),
            splits=pl.Series(splits),
            gain_pct=pl.when(total > 0).then(100 * pl.col("gain") / total).otherwise(0.0),
            rank=pl.col("gain").rank("min", descending=True).over("stage"),
        )
        .sort("stage", "rank", "feature")
    )
