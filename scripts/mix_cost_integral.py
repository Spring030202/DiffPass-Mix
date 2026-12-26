"""Score frozen W2 policies by integrating out one priority at a time.

For fixed W1 and W2 tapes, an item of cost c fits iff its priority precedes
the first other item whose cumulative cost exceeds cap-c. The observed
threshold equals this leave-one-out threshold on inclusion. Given all keys
except i and j, the two are included together iff both precede the threshold
at cap-c_i-c_j among the others. On that event their observed threshold is
that very threshold. Independent keys thus imply E[I_i I_j / (p_i p_j)] = 1
for distinct items, provided any two fit. This cancels cross terms in MSE.

Complete W2 outcomes and costs are accessible ONLY in this post-hoc scorer,
never in designs or in the pay-before-read replay. No independent test data.
"""

import sys
from dataclasses import replace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import f1_replay as f
from mix_cost_research import OUT, load, deny
from mix_rare import sparse, variants

DEST = OUT / "integral"
STREAM = "mix_cost_integral_v1"
DRAWS = 20_000
CHUNK = 500
K = 10
METHODS = ("Mix", "FlatCost", "Mix-R", "Mix-R0", "Tilt")
AXES = (1, 2)


def posthoc(y, costs, cap, u, fit, design, action):
    """Integrate a unit key conditional on every other key, keeping W1 fixed."""
    r, n, arms = u.shape
    group, w, wp = design
    f.require(arms == 2 and y.shape == costs.shape == (n, 2), "unexpected tape")
    active = np.ones_like(u, dtype=bool)
    active[:, :, 1] = ~group
    weight = w.copy()
    weight[:, :, 0] = np.where(group, wp, weight[:, :, 0])
    keys = np.where(active, u / weight, np.inf)
    cost = np.broadcast_to(costs, u.shape).copy()
    cost[:, :, 0] += group * cost[:, :, 1]
    cost[:, :, 1] *= ~group
    f.require(2 * cost.max() <= cap, "joint inclusion may be impossible")
    np.testing.assert_array_equal(action.paid, min(cap, costs.sum()))

    flat = keys.reshape(r, -1)
    order = flat.argsort(axis=1, kind="stable")
    ordered = np.take_along_axis(flat, order, axis=1)
    cumulative = np.take_along_axis(cost.reshape(r, -1), order, axis=1).cumsum(1)
    count = ((cumulative <= cap) & np.isfinite(ordered)).sum(1)
    np.testing.assert_array_equal(count, action.complete)
    padded = np.pad(ordered, ((0, 0), (0, 1)), constant_values=np.inf)
    tau = padded[np.arange(r), count]
    np.testing.assert_array_equal(tau, action.threshold)
    included = keys < tau[:, None, None]

    # If i did not fit, its predecessors alone already exceed cap-c_i. The
    # relevant crossing is therefore unaffected by deleting i. Row offsets
    # let one searchsorted handle every row without mixing different paths.
    stride = max(cap, int(costs.sum())) + 1
    offset = np.arange(r)[:, None] * stride
    first = (
        np.searchsorted(
            (cumulative + offset).ravel(), cap - cost.reshape(r, -1) + offset, side="right"
        )
        - np.arange(r)[:, None] * flat.shape[1]
    )
    leave_one = np.take_along_axis(padded, first, axis=1).reshape(u.shape)
    threshold = np.where(included, tau[:, None, None], leave_one)
    # Independent slow check on every live unit of the first row of each batch.
    indices = np.flatnonzero(active[0].ravel())
    row_cost = cost[0].ravel()
    for i in indices:
        others = indices[indices != i]
        others = others[np.argsort(flat[0, others])]
        crossing = np.flatnonzero(np.cumsum(row_cost[others]) > cap - row_cost[i])
        direct = flat[0, others[crossing[0]]] if crossing.size else np.inf
        f.require(direct == threshold[0].ravel()[i], "leave-one-out threshold mismatch")
    p = np.where(active, np.minimum(1.0, weight * threshold), 1.0)
    f.require((p > 0).all(), "zero inclusion probability")
    np.testing.assert_array_equal(active & (u < p), included)

    residual = (y - fit.mean) * [-1.0, 1.0] / n
    residual[:, :, 0] += group * residual[:, :, 1]
    residual[:, :, 1] *= ~group
    positive = np.broadcast_to(y.astype(int), u.shape).copy()
    positive[:, :, 0] += group * positive[:, :, 1]
    positive[:, :, 1] *= ~group
    truth = (y @ [-1.0, 1.0]).mean()
    error = action.estimate - truth
    ht = included * residual / p
    np.testing.assert_allclose((ht - residual).sum(AXES), error, rtol=0, atol=1e-13)
    np.testing.assert_allclose(((1 - p) * ht**2).sum(AXES), action.variance, rtol=0, atol=1e-13)
    risk = (1 - p) / p * residual**2 * 1e6
    return dict(
        integrated=risk.sum(AXES),
        positive=(risk * (positive > 0)).sum(AXES),
        negative=(risk * (positive == 0)).sum(AXES),
        expected_missed=((1 - p) * positive).sum(AXES),
        observed_missed=(~included * positive).sum(AXES),
        realized=error**2 * 1e6,
        variance=action.variance * 1e6,
        paired=group.sum(1),
        threshold=action.threshold,
        ledger=(action.successes + 128 * action.failures).astype("u1"),
    )


def batch(x, y, cap, u, v, verify):
    a = f.stage(x, cap, u)["Mix"]
    history = a.successes, a.failures
    fit, pv = f.posterior(*history, K)
    flat = replace(fit, cost=np.broadcast_to(fit.cost.mean(AXES, keepdims=True), fit.cost.shape))
    choices = [
        ("Mix", fit, f.decide(fit, pv, cap)),
        ("FlatCost", flat, f.decide(flat, pv, cap)),
        *variants(*history, K, cap),
    ]
    f.require(tuple(m for m, _, _ in choices) == METHODS, "method drift")
    actions = {m: f.priority(y, cap, v, h, *d) for m, h, d in choices}
    if verify:
        frozen = f.stage(y, cap, v, history)
        for m in ("Mix", "FlatCost"):
            for field in ("estimate", "successes", "failures", "threshold"):
                np.testing.assert_array_equal(getattr(frozen[m], field), getattr(actions[m], field))

    # First access to the complete W2 reference occurs after all actions.
    wins, costs = y.reference()
    result = {
        "opening": (a.successes + 128 * a.failures).astype("u1"),
        "gate": sparse(a.successes, K),
    }
    for m, h, d in choices:
        scores = posthoc(wins, costs, cap, v, h, d, actions[m])
        result.update({m + "_" + key: arr for key, arr in scores.items()})
    return result


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def summarize(raw, rate, cap):
    rows, pairs = [], []
    for m in METHODS:
        vals = {k[len(m) + 1 :]: a for k, a in raw.items() if k.startswith(m + "_")}
        risk, loss = vals["integrated"], vals["realized"]
        common = dict(rate=rate, cap=cap, paths=len(risk), method=m)
        rows.append(
            dict(
                **common,
                sparse_paths=raw["gate"].sum(),
                paired_units=vals["paired"].sum(),
                integral_x1e6=risk.mean(),
                mcse_x1e6=se(risk),
                positive_x1e6=vals["positive"].mean(),
                negative_x1e6=vals["negative"].mean(),
                paths_positive_risk=(vals["positive"] > 0).sum(),
                expected_missed=vals["expected_missed"].sum(),
                observed_missed=vals["observed_missed"].sum(),
                realized_x1e6=loss.mean(),
                realized_mcse_x1e6=se(loss),
                mean_variance_x1e6=vals["variance"].mean(),
                realized_minus_integral_x1e6=(loss - risk).mean(),
                gap_mcse_x1e6=se(loss - risk),
            )
        )
        for ref in ("Mix", "FlatCost"):
            if m == ref:
                continue
            diff = risk - raw[ref + "_integrated"]
            pairs.append(
                dict(
                    **common,
                    reference=ref,
                    difference_x1e6=diff.mean(),
                    paired_mcse_x1e6=se(diff),
                )
            )
    return rows, pairs


def run():
    x, y = load(2, K)
    f.require(x.n == y.n == 64 and x.k == y.k == K, "wrong pool")
    u, v = (f.uniforms(STREAM, x.n, K, start, DRAWS) for start in (0, 10))
    summary, contrasts = [], []
    DEST.mkdir(parents=True, exist_ok=True)
    for rate in (10, 20):
        cap = f.limit(x.n, K, rate)
        chunks = []
        for start in range(0, DRAWS, CHUNK):
            idx = slice(start, start + CHUNK)
            chunks.append(batch(x, y, cap, u[idx], v[idx], start == 0))
        raw = {key: np.concatenate([b[key] for b in chunks]) for key in chunks[0]}
        np.savez_compressed(DEST / f"paths_b{rate}.npz", **raw)
        rows, pairs = summarize(raw, rate, cap)
        summary.extend(rows)
        contrasts.extend(pairs)
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
    pd.DataFrame(summary).to_csv(DEST / "summary.csv", index=False)
    pd.DataFrame(contrasts).to_csv(DEST / "paired.csv", index=False)


if __name__ == "__main__":
    sys.addaudithook(deny)
    with threadpool_limits(1):
        run()
