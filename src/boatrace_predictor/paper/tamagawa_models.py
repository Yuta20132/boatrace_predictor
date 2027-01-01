"""Frozen inference path from notebook 36, without labels or payouts."""

import numpy as np

from boatrace_predictor import venue_study as vs
from boatrace_predictor.models import tamagawa_autumn as autumn
from boatrace_predictor.models import tamagawa_pairing as pairing
from boatrace_predictor.models import tamagawa_routes as routes
from boatrace_predictor.models import tamagawa_service as service
from boatrace_predictor.models import tamagawa_water as thermal
from boatrace_predictor.models.tamagawa import KEY, TIMES, matrix
from boatrace_predictor.models.tamagawa_attack import design as attack_x
from boatrace_predictor.models.tamagawa_attack import redistribute
from boatrace_predictor.models.tamagawa_escape import combine
from boatrace_predictor.models.tamagawa_escape_form import (
    apply_escape,
)
from boatrace_predictor.models.tamagawa_flow import scenarios
from boatrace_predictor.models.tamagawa_follow import design as link_design
from boatrace_predictor.models.tamagawa_lineup import (
    reweight,
)
from boatrace_predictor.models.tamagawa_makurizashi import METHOD
from boatrace_predictor.models.tamagawa_makurizashi import blend as ms_blend
from boatrace_predictor.models.tamagawa_makurizashi import design as ms_design
from boatrace_predictor.models.tamagawa_mix import Mix
from boatrace_predictor.models.tamagawa_national import features as form
from boatrace_predictor.models.tamagawa_places import technique_given_winner
from boatrace_predictor.models.tamagawa_recent import WINDOWS, design
from boatrace_predictor.models.tamagawa_stretch import boat_effects
from boatrace_predictor.models.tamagawa_tactics import LABELS, update


def predict(bundle, f, history):
    fixed = bundle["fixed"]
    direct = bundle["direct"]
    tactics = bundle["tactics"]
    tactics_choice = bundle["tactics_choice"]
    places = bundle["places"]
    constant = bundle["constant"]
    flow = bundle["flow"]
    split = bundle["split"]
    old_escape = bundle["old_escape"]
    chosen = bundle["chosen"]
    prev = bundle["prev"]
    line = bundle["line"]
    stretch = bundle["stretch"]
    legacy = bundle["legacy"]
    last = bundle["last"]
    attack = bundle["attack"]
    ms_bundle = bundle["ms_bundle"]
    route = bundle["route"]
    model = bundle["model"]
    experts35 = bundle["experts35"]
    recent = history["recent"]
    player = history["player"]
    es = history["es"]
    rates = history["rates"]
    ms = history["ms"]
    thermal_stats = history["thermal_stats"]
    stats33 = history["stats33"]
    stats36 = history["stats36"]
    motor35 = history["motor35"]

    def prior(mix, f, w):
        r = flow.ratios(scenarios(f))
        r[:, 0] = constant[0]
        return combine(mix.predict(r), split.predict(f), w[:, :, 0], 0.1, 0.1)

    def history_features(f, mode):
        return form(
            f.join(
                es.select(
                    *KEY,
                    "edge2",
                    "edge3",
                    "away_edge2",
                    "away_edge3",
                    "combined2",
                    "combined3",
                    "local_diff2",
                    "local_diff3",
                ),
                on=KEY,
                how="left",
                validate="1:1",
                maintain_order="left",
            ),
            mode,
        )

    def baseline19(f, p, w):
        return apply_escape(
            p, old_escape.predict(p, history_features(f, chosen)), w[:, :, 0], "third"
        )

    def recent_x(f, mode, windows=WINDOWS):
        return design(
            f.select(KEY).join(recent, on=KEY, how="left", validate="1:1", maintain_order="left"),
            mode,
            windows,
        )

    def aligned(f):
        return f.select(KEY).join(recent, on=KEY, how="left", validate="1:1", maintain_order="left")

    def baseline20(f, p, w):
        return prev.predict(baseline19(f, p, w), recent_x(f, "combined"), "places")

    def complete(f):
        vals = f.select(TIMES).to_numpy().astype(float).reshape(-1, 6, 3)
        return (np.isfinite(vals) & (vals > 0)).all((1, 2))

    def effects(f, z):
        plain, full, extra = stretch.predict(f, z)
        a = boat_effects(plain, full, extra)
        a[~complete(f)] = 0
        return a, plain, full

    def subset(a, kind):
        return (
            a
            if kind == "all"
            else a[:, :, [0, 10]]
            if kind == "reversal"
            else np.delete(a, [0, 10], axis=2)
        )

    def base22(p, x, kind="all"):
        return legacy["models"][kind].predict(p, subset(x, kind), legacy["stage"])

    def q_makuri(w, original, proposal, control):
        scaled = w * (proposal / control.clip(1e-10))[:, None, :]
        return (scaled / scaled.sum(2, keepdims=True))[:, :, LABELS.index("まくり")]

    def q_ms(w, proposal, control):
        scaled = w * (proposal / control.clip(1e-10))[:, None, :]
        return (scaled / scaled.sum(2, keepdims=True))[:, :, LABELS.index(METHOD)]

    def standard(p):
        a = p.reshape(-1, 6, 5, 4)
        pair = a.sum(3)
        return pair / pair.sum(2, keepdims=True), a / pair[..., None]

    def adjust(p, cond, stage):
        s, t = standard(p)
        return (s if stage == "third" else cond[0], t if stage == "second" else cond[1])

    def special(f, z, p):
        adj = ms_bundle["models"]["all"].conditional(p, ms_design(f, rates, z, "all"))
        return adjust(p, adj, ms_bundle["stage"])

    def national_prior(f):
        dated = f.select(KEY).join(
            rates.select(*KEY, "race_date"),
            on=KEY,
            how="left",
            maintain_order="left",
            validate="1:1",
        )
        assert not dated["race_date"].null_count()
        return routes.course_prior(ms, f.with_columns(dated["race_date"]))

    def detailed(f, z):
        return route.conditional(national_prior(f), routes.features(f, rates, z))

    def residual(original, proposal, control):
        q = original * proposal / control.clip(1e-10)
        return q / q.sum(1, keepdims=True)

    def forecast(p, qm, qs, cond, mscond, new, ready, a, b):
        mass = p.reshape(-1, 6, 20).sum(2)
        total = mass[:, 2:5] * (qm + qs)[:, 2:5]
        part = qs[:, 2:5] / (qm + qs)[:, 2:5].clip(1e-12)
        win = np.where(ready[:, None], new[0], total)
        share = np.where(ready[:, None], new[1], part)
        r, m, s = redistribute(p, qm, qs, win, share, a, b)
        joint = ms_blend(r, cond, mscond, m * ready[:, None], s * ready[:, None])
        return joint, (1 - a) * total + a * win, (1 - b) * part + b * share

    def base31(p, qm, qs, cond, old, new, ready, detail):
        return forecast(p, qm, qs, cond, (detail[0], old[1]), new, ready, 0.0, 1.0)[0]

    def water_inputs(f):
        national, meta = thermal.features(f, thermal_stats)
        local = autumn.features(f, stats33, "motor")
        return tuple(
            np.concatenate([a, b], axis=-1) for a, b in zip(national, local, strict=True)
        ), meta

    def service_inputs(f, mode):
        sx = service.features(f, motor35, mode if mode != "joint" else "both")
        wx, meta = water_inputs(f)
        row = f.select(KEY).join(motor35, on=KEY, how="left", validate="1:1", maintain_order="left")

        def col(k):
            return row[k].fill_null(0).to_numpy().reshape(-1, 6)

        aux = np.column_stack(
            [
                meta,
                (col("days") >= 150).mean(1),
                col("recent_change").sum(1),
                col("late_slump").max(1),
                col("delta").std(1),
                col("recovery").std(1),
            ]
        )
        if mode == "joint":
            sx = tuple(np.concatenate([a, b], axis=-1) for a, b in zip(wx, sx, strict=True))
        return sx, aux

    def inputs36(f, mode):
        sx, aux = service_inputs(f, "joint")
        if mode == "prior35":
            return sx, aux
        add = pairing.features(f, stats36, "all" if mode == "joint" else mode)
        if mode == "joint":
            add = tuple(np.concatenate([x, y], axis=-1) for x, y in zip(sx, add, strict=True))
        return add, aux

    individual = np.stack([vs.probabilities(m, f) for m in fixed.values()])
    q = direct.predict(matrix(f, original=True))
    d, _, u = tactics.predict(f)
    old = update((individual.mean(0) + q) / 2, d, u, *tactics_choice["choices"]["selected"])
    w = technique_given_winner(tactics, f)
    mix = Mix.prepare(f, old, places, w)
    previous = prior(mix, f, w)
    base = baseline20(f, previous, w)
    z, proposal, control = line.predict(f, aligned(f))
    original = tactics.predict(f)[1]
    base = reweight(base, w, original, residual(original, proposal, control), 1.0)
    x = effects(f, z)[0]
    old22 = base22(base, x)
    oldcond = last["model"].conditional(old22, link_design(f, z))
    qm = q_makuri(w, original, proposal, control)
    ready = complete(f)

    new = attack.predict(attack_x(f, z, player))
    mscond = special(f, z, old22)

    detail = detailed(f, z)

    p = base31(old22, qm, q_ms(w, proposal, control), oldcond, mscond, new, ready, detail)

    variants = {"A": p}
    for name, mode in [("B", "switch"), ("C", "prior35")]:
        reg, gating = experts35[mode]
        features, aux = inputs36(f, mode)
        variants[name] = thermal.mix(p, reg.conditional(p, features), gating.predict(aux))
    idx = p.argmax(1)
    n = np.arange(len(p))
    probs = individual.max(2)
    votes = ((individual.argmax(2) == idx) & (probs >= 0.11) & (probs < 0.15)).sum(0)
    eligible = (
        (votes >= 6)
        & (idx == q.argmax(1))
        & ((idx >= 20) | (d < 0.55))
        & (previous[n, idx] >= old[n, idx])
        & (p[n, idx] >= previous[n, idx])
    )
    return {
        name: (dist, eligible & model.predict(dist) & (dist.argmax(1) == idx))
        for name, dist in variants.items()
    }
