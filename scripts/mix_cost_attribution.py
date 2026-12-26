"""Offline F1 W2 attribution of Mix vs FlatCost using frozen common random draws.

Outcomes enter diagnostics only after the policies have completed. Pathwise signed
contributions to MSE include split cross terms, hence may have either sign.
"""

import sys
from dataclasses import replace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from mix_cost_research import deny, load
import f1_replay as f1

ROOT = f1.ROOT
OUT = ROOT / "outputs/mix_cost_v1/attribution"
BASE = ROOT / "outputs/f1_mix"
PAIRS = {"f1_001": 1, "f1_002": 2}


def verify(pool, rate, method, action, truth):
    if rate == 10:
        assert pool == "f1_002"
        stats = pd.read_csv(BASE / pool / "tight10.csv").set_index("method").loc[method]
        err = action.estimate - truth
        np.testing.assert_allclose(
            [truth, err.mean(), np.mean(err**2)],
            [stats.truth, stats.bias, stats.mse],
            rtol=0,
            atol=1e-14,
        )
    else:
        key = "carry_W2_" + method
        with np.load(BASE / pool / f"replay/main_k10_b{rate}.npz", allow_pickle=False) as z:
            np.testing.assert_allclose(action.estimate, z[key][:, 0], rtol=0, atol=1e-12)
            np.testing.assert_array_equal(
                action.successes + 128 * action.failures, z[key + "_ledger"]
            )


def analyze(pool, rate, w1, w2):
    n = w2.n
    cap = f1.limit(n, 10, rate)
    u, v = [f1.uniforms(f1.STREAM, n, 10, start, f1.R) for start in (0, 10)]
    start = f1.stage(w1, cap, u)["Mix"]
    fit, pv = f1.posterior(start.successes, start.failures, 10)
    flat = replace(fit, cost=np.broadcast_to(fit.cost.mean((1, 2), keepdims=True), fit.cost.shape))
    designs = {name: f1.decide(h, pv, cap) for name, h in (("Mix", fit), ("FlatCost", flat))}
    designs["MixGroupFlatWeight"] = (designs["Mix"][0], *designs["FlatCost"][1:])
    designs["FlatGroupMixWeight"] = (designs["FlatCost"][0], *designs["Mix"][1:])
    actions = {m: f1.priority(w2, cap, v, fit, *design) for m, design in designs.items()}
    # Only now access the target labels, number of visits to first failure and full W1 grades.
    y, ff = w2.reference()
    _, prior_length = w1.reference()
    signs = np.array([-1.0, 1.0])
    truth = (y @ signs).mean()
    residual = (y - fit.mean) * signs / n
    prior_err = -residual.sum((1, 2))
    paths, summaries, tasks = [], [], []
    for method, action in actions.items():
        if method in ("Mix", "FlatCost"):
            verify(pool, rate, method, action, truth)
        np.testing.assert_array_equal(action.paid, min(cap, ff.sum()))
        group, wa, wp = designs[method]
        weight = np.where(group[..., None], wp[..., None], wa)
        p = np.minimum(1.0, weight * action.threshold[:, None, None])
        known = (action.successes == w2.k) | (action.failures == 1)
        done = np.where(group[..., None], known.all(2, keepdims=True), known)
        missed = y & ~done
        parts = residual * (done / p - 1.0)
        err = parts.sum((1, 2))
        np.testing.assert_allclose(err, action.estimate - truth, rtol=0.0, atol=1e-12)
        miss, seen, fail = [(parts * mask).sum((1, 2)) for mask in (missed, y & done, ~y)]
        np.testing.assert_allclose(err, miss + seen + fail, rtol=0, atol=1e-12)
        correction = err - prior_err
        mse = np.mean(err**2)
        ids = dict(pool=pool, rate=rate, method=method)
        d = pd.DataFrame(
            dict(
                **ids,
                draw=np.arange(f1.R),
                paid=action.paid,
                paired_tasks=group.sum(1),
                positives_missed=missed.sum((1, 2)),
                positives_incomplete=(y & ~known).sum((1, 2)),
                prior_error=prior_err,
                correction=correction,
                missed_error=miss,
                seen_error=seen,
                failure_error=fail,
                error=err,
                squared_error=err**2,
            )
        )
        paths.append(d)
        any_miss = missed.any((1, 2))
        summaries.append(
            dict(
                **ids,
                cap=cap,
                full_cost=int(ff.sum()),
                truth=truth,
                mse=mse,
                bias=err.mean(),
                bias_squared=err.mean() ** 2,
                variance=err.var(),
                prior_bias=prior_err.mean(),
                prior_mse=np.mean(prior_err**2),
                correction_mean=correction.mean(),
                correction_variance=correction.var(),
                prior_variance=prior_err.var(),
                double_covariance=2
                * np.mean((prior_err - prior_err.mean()) * (correction - correction.mean())),
                paired_tasks=group.sum(1).mean(),
                completed_arms=done.sum((1, 2)).mean(),
                paths_missed=any_miss.sum(),
                avg_missed=missed.sum((1, 2)).mean(),
                mse_from_miss_paths=np.mean(err**2 * any_miss),
                mse_from_no_miss_paths=np.mean(err**2 * ~any_miss),
                missed_contribution=np.mean(err * miss),
                seen_contribution=np.mean(err * seen),
                failure_contribution=np.mean(err * fail),
                success_mse=np.mean((miss + seen) ** 2),
                failure_mse=np.mean(fail**2),
                twice_cross=np.mean(2 * (miss + seen) * fail),
            )
        )
        for i, a in np.ndindex(y.shape):
            idx = np.s_[:, i, a]
            known_prior = (start.successes[idx] == 10) | (start.failures[idx] == 1)
            tasks.append(
                dict(
                    **ids,
                    task_index=i,
                    arm="AB"[a],
                    w2_passed=int(y[i, a]),
                    w1_length=prior_length[i, a],
                    w1_known=known_prior.mean(),
                    w2_length=ff[i, a],
                    prior_mean=fit.mean[idx].mean(),
                    prior_cost=fit.cost[idx].mean(),
                    priority=weight[idx].mean(),
                    p_avg=p[idx].mean(),
                    p_saturated=(p[idx] == 1).mean(),
                    paired=group[:, i].mean(),
                    completed=done[idx].mean(),
                    misses=int(missed[idx].sum()),
                    contribution=np.mean(parts[idx] * err),
                    completed_given_w1_known=done[idx][known_prior].mean()
                    if known_prior.any()
                    else np.nan,
                    completed_given_w1_unfinished=done[idx][~known_prior].mean()
                    if not known_prior.all()
                    else np.nan,
                )
            )
    return pd.concat(paths), pd.DataFrame(summaries), pd.DataFrame(tasks)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    all_data = []
    for pool, pair in PAIRS.items():
        windows = load(pair)
        for rate in [10, 20, 30, 40] if pool == "f1_002" else [20, 30, 40]:
            all_data.append(analyze(pool, rate, *windows))
    paths, summary, tasks = [pd.concat(tables, ignore_index=True) for tables in zip(*all_data)]
    paths.to_csv(OUT / "paths.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    summary.to_csv(OUT / "summary.csv", index=False)
    tasks.to_csv(OUT / "arms.csv", index=False)
    p = paths.pivot(index=["pool", "rate", "draw"], columns="method", values="squared_error")
    effect = pd.DataFrame(
        dict(
            delta=p.Mix - p.FlatCost,
            weight_effect=((p.Mix - p.MixGroupFlatWeight) + (p.FlatGroupMixWeight - p.FlatCost))
            / 2,
            grouping_effect=((p.Mix - p.FlatGroupMixWeight) + (p.MixGroupFlatWeight - p.FlatCost))
            / 2,
        )
    )
    np.testing.assert_allclose(
        effect.delta, effect.weight_effect + effect.grouping_effect, atol=1e-15
    )
    g = effect.groupby(level=["pool", "rate"])
    result = g.mean().join(g.sem().add_suffix("_mcse"))
    result.to_csv(OUT / "effects.csv")
    print((result * 1e6).round(4))


if __name__ == "__main__":
    sys.addaudithook(deny)
    with threadpool_limits(1):
        main()
