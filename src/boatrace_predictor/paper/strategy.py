"""Three frozen Omura portfolios, each with its own virtual 100 yen stake."""

from collections import Counter
from math import isfinite

import polars as pl

from boatrace_predictor.backtesting.votes import MODELS
from boatrace_predictor.models.finish_order.trifecta import validate_trifecta_probs

PORTFOLIOS = {"fixed": ("4-B", "at_least_two"), "quarterly": ("all_three",)}
FLAGS = dict.fromkeys(
    (
        "basic",
        "racer",
        "motor",
        "boat",
        "exhibition",
        "weather",
        "relative",
        "wind_components",
        "derived",
    ),
    True,
)


def check_inputs(frame):
    if frame["entry_number"].sort().to_list() != list(range(1, 7)):
        raise ValueError("six_boats_required")
    for col in (
        "wind_direction_number",
        "wind_speed_mps",
        "national_win_rate",
        "rank_number",
        "exhibition_course",
        "exhibition_time_sec",
        "exhibition_st",
        "wave_height_cm",
        "water_temperature_c",
    ):
        if any(v is None or not isfinite(v) for v in frame[col]):
            raise ValueError(f"missing_{col}")
    if not frame["rank_number"].is_in([1, 2, 3, 4]).all():
        raise ValueError("invalid_rank")
    if not frame["wind_direction_number"].is_between(1, 17).all():
        raise ValueError("invalid_wind")
    if frame["exhibition_course"].sort().to_list() != list(range(1, 7)):
        raise ValueError("invalid_exhibition")
    for col in ("wind_direction_number", "wind_speed_mps", "wave_height_cm", "water_temperature_c"):
        if frame[col].n_unique() != 1:
            raise ValueError("inconsistent_weather")


def predict(models, frame):
    check_inputs(frame)
    if set(models) != set(MODELS):
        raise ValueError("incomplete ensemble")
    distributions = {}
    for key, predictor in models.items():
        rows = predictor.predict_race(frame.select(predictor.models.feature_columns))
        validate_trifecta_probs(rows)
        distributions[key] = {f"{r.first}-{r.second}-{r.third}": r.probability for r in rows}
    return distributions


def decide(frame: pl.DataFrame, tops: list[tuple[str, float]], group: str):
    check_inputs(frame)
    if len(tops) != 8 or any(not 0 <= p <= 1 for _, p in tops):
        raise ValueError("invalid votes")
    counts = Counter(t for t, _ in tops)
    best = max(counts.values())
    leaders = [t for t, n in counts.items() if n == best]
    ticket = leaders[0] if len(leaders) == 1 else None
    probs = [p for t, p in tops if t == ticket]
    four = sum(0.12 <= p < 0.15 for p in probs)
    eight = sum(0.10 <= p < 0.15 for p in probs)
    rank = int(frame["rank_number"].is_in([1, 2]).sum())
    win = frame["national_win_rate"]
    gap = round(win.max() - win.min(), 2)
    flags = {"4-B": four >= 4 and rank >= 4, "4-C": four >= 4 and gap < 4, "7-A": eight == 8}
    total = sum(flags.values())
    blocked = None
    if ticket is None:
        blocked = "tie"
    elif 3 <= frame["wind_direction_number"][0] <= 7:
        blocked = "tailwind"
    elif frame["wind_speed_mps"][0] == 3:
        blocked = "wind_3"
    selected = {"4-B": flags["4-B"], "at_least_two": total >= 2, "all_three": total == 3}
    return dict(
        ticket=ticket,
        votes=best,
        band12=four,
        band10=eight,
        a_class=rank,
        gap=gap,
        matches=flags,
        blocked=blocked,
        decisions={
            k: blocked or ("buy" if selected[k] else "outside_rule") for k in PORTFOLIOS[group]
        },
    )
