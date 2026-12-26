"""F1-only two-window replay with pay-before-read access to genuine graded prefixes.

No network, model, subprocess or secret dependencies. The sampler builds its order
before its first read and does not consume reference labels, prefix lengths or prices.
Costs and target labels are joined only in the scoring phase.
"""

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from bf_mix import METHODS
from blind_ci import calibrated, multiplier, wald
from blind_open import opening
from diffpass.data.loader import seed_for
from diffpass.metrics.stats import coverage_stats
from diffpass.riskfirst import Result, mixture, weights
from history_shrink import Calibration, paid_pairs, score
from rf_data import uniforms
from rf_joint import posterior
from rf_mix import decide
from rf_rolling import pooled
from rf_rollcontrol import order_for

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/f1_mix/f1_001"
DROP = "the_well_shear_flow_Reynolds_1e5_Schmidt_5e-1.hdf5"
R = 2000
STREAM = "f1_001"
RATES = (30, 20, 40)
KSET = (10, 8, 5)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def limit(n, k, rate):
    return round(2 * n * k * rate / 100)


@dataclass(frozen=True)
class Window:
    grades: np.ndarray
    tokens: np.ndarray | None = None
    amount: np.ndarray | None = None
    estimated: np.ndarray | None = None

    def __post_init__(self):
        g = self.grades
        require(g.ndim == 3 and g.shape[1] == 2 and g.dtype.kind in "bi", "grade shape or dtype")
        require(np.isin(g, [-1, 0, 1]).all(), "nonbinary grade")
        for x in (self.tokens, self.amount, self.estimated):
            require(x is None or x.shape == g.shape, "expense shape")

    @property
    def k(self):
        return self.grades.shape[2]

    @property
    def n(self):
        return len(self.grades)

    def ask(self, ids, arms, trial):
        """Only queries for which the calling path has reserved a paid read."""
        value = self.grades[ids, arms, trial]
        require((value >= 0).all(), "missing required grade, replay aborted")
        return value.astype(bool)

    def reference(self):
        """For the isolated scorer. Missing suffixes are never converted to grades."""
        won = (self.grades == 1).all(2)
        ff = np.where(won, self.k, 1 + np.argmax(self.grades != 1, axis=2))
        used = np.arange(self.k) < ff[..., None]
        require(not (used & (self.grades < 0)).any(), "incomplete first-failure prefix")
        return won, ff

    def costs(self, visits):
        """Index only consumed trials. NaN in an unused tail cannot enter the ledger."""
        i, a = np.arange(self.n)[:, None], np.arange(2)
        for prices in (self.tokens, self.amount):
            if prices is None:
                yield np.full(visits.shape[:-2], np.nan)
                continue
            c = np.pad(prices.cumsum(axis=2), ((0, 0), (0, 0), (1, 0)))
            paid = c[i, a, visits]
            if prices is self.amount:
                require((np.isnan(paid) | (np.isfinite(paid) & (paid >= 0))).all(), "invalid fee")
            else:
                require(np.isfinite(paid).all() and (paid >= 0).all(), "missing paid resource")
            yield paid.sum((-2, -1))

    def estimated_cost(self, visits):
        """Separate list-price estimate. Never substituted for a missing settlement."""
        if self.estimated is None:
            return np.full(visits.shape[:-2], np.nan)
        c = np.pad(self.estimated.cumsum(axis=2), ((0, 0), (0, 0), (1, 0)))
        value = c[np.arange(self.n)[:, None], np.arange(2), visits]
        require(np.isfinite(value).all() and (value >= 0).all(), "unknown estimated fee")
        return value.sum((-2, -1))


def window(ids, records, start, k, reverse=False):
    """-1 and NaN denote absent entries, never usable as outcomes or costs."""
    shape = (len(ids), 2, k)
    grades = np.full(shape, -1, np.int8)
    tokens, amount, estimate = (np.full(shape, np.nan) for _ in range(3))
    estimates_present = False
    for i, item in enumerate(ids):
        for a, arm in enumerate("BA" if reverse else "AB"):
            for j in range(k):
                key = (item, arm, start + j)
                if key not in records:
                    continue
                z = records[key]
                y, t, cost = z["passed"], z["tokens"], z["amount_cny"]
                require(
                    y in (0, 1) and isinstance(t, (int, np.integer)) and t > 0,
                    "grade or token count",
                )
                observed = z.get("estimated_cny")
                if observed is not None:
                    require(np.isfinite(observed) and observed >= 0, "invalid estimated fee")
                    estimate[i, a, j] = observed
                    estimates_present = True
                if cost is None:
                    require(
                        z.get("settled") is False and observed is not None, "unverified receipt"
                    )
                else:
                    require(
                        z.get("settled", True) is True and np.isfinite(cost) and cost >= 0,
                        "invalid fee",
                    )
                    amount[i, a, j] = cost
                grades[i, a, j], tokens[i, a, j] = y, t
    return Window(grades, tokens, amount, estimate if estimates_present else None)


def _charge(tape, cap, order, group):
    """Advance each path through its own queue. A paired unit buys A then B.

    Order codes are flattened arm indices. For paired i, only the 2*i unit
    is live. Neither table lengths nor future responses enter any stopping rule.
    """
    r, n = group.shape
    k = tape.k
    require(n == tape.n and cap >= 4 * k, "insufficient budget or task mismatch")
    paid = np.zeros(r, int)
    successes = np.zeros((r, n, 2), np.int16)
    failures = np.zeros_like(successes)
    remaining = 2 * n - group.sum(1)
    for col in range(order.shape[1]):
        draw = np.flatnonzero((paid < cap) & (col < remaining))
        if not len(draw):
            break
        task, first = np.divmod(order[draw, col], 2)
        paired = group[draw, task]
        require(not (paired & (first == 1)).any(), "duplicate pair position")
        for offset in range(2):
            active = (
                np.arange(len(draw)) if offset == 0 else np.flatnonzero(paired & (paid[draw] < cap))
            )
            for j in range(k):
                if not len(active):
                    break
                d, i, a = draw[active], task[active], first[active] + offset
                paid[d] += 1
                good = tape.ask(i, a, j)
                successes[d, i, a] += good
                failures[d, i, a] += ~good
                active = active[good & (paid[d] < cap)]
    require((paid <= cap).all(), "budget violation")
    require(((successes + failures).sum((1, 2)) == paid).all(), "repeated unit")
    known = (failures == 1) | (successes == k)
    done = known.copy()
    done[:, :, 0] &= ~group | known[:, :, 1]
    done[:, :, 1] &= ~group
    count = done.sum((1, 2))
    return successes, failures, paid, done, count


def _residual(s, k, fit):
    return ((s == k).astype(float) - fit.mean) * [-1.0, 1.0]


def priority(tape, cap, u, fit, group, w, wp):
    """Online equivalent of rf_mix.mixed, including first unfinished priority."""
    r, n, _ = u.shape
    group = np.broadcast_to(group, (r, n))
    weight = np.broadcast_to(w, u.shape).copy()
    weight[:, :, 0] = np.where(group, wp, weight[:, :, 0])
    require(np.isfinite(weight).all() and (weight > 0).all(), "invalid priority weight")
    keys = u / weight
    keys[:, :, 1][group] = np.inf
    keys = keys.reshape(r, -1)
    order = keys.argsort(axis=1, kind="stable")
    ordered = np.take_along_axis(keys, order, axis=1)
    require(
        not ((ordered[:, 1:] == ordered[:, :-1]) & np.isfinite(ordered[:, 1:])).any(),
        "tied random priority",
    )
    s, f, paid, done, count = _charge(tape, cap, order, group)
    tau = np.full(r, np.inf)
    partial = np.flatnonzero(count < 2 * n)
    tau[partial] = ordered[partial, count[partial]]
    require(
        (tau > 0).all() and np.array_equal(keys < tau[:, None], done.reshape(r, -1)),
        "invalid threshold",
    )
    p = np.minimum(1.0, weight * tau[:, None, None])
    z = _residual(s, tape.k, fit)
    z[:, :, 0] += group * z[:, :, 1]
    ht = np.where(done, z, 0.0) / p
    est = ((fit.mean[:, :, 1] - fit.mean[:, :, 0]).sum(1) + ht.sum((1, 2))) / n
    var = ((1 - p) * ht**2).sum((1, 2)) / n**2
    return Result(est, paid, s, f, var, tau, count)


def _uniform(tape, cap, u, fit=None):
    r, n, _ = u.shape
    order = 2 * u[:, :, 0].argsort(axis=1, kind="stable")
    s, f, paid, done, count = _charge(tape, cap, order, np.ones((r, n), bool))
    d = (s == tape.k).astype(float) @ [-1, 1]
    prior = np.zeros_like(d) if fit is None else fit.mean[:, :, 1] - fit.mean[:, :, 0]
    est = prior.mean(1) + ((d - prior) * done[:, :, 0]).sum(1) / count
    blank = np.full(r, np.nan)
    return Result(est, paid, s, f, blank, blank, count)


def _stratified(tape, cap, u, fit, pv, paired):
    r, n, _ = u.shape
    if paired:
        v, c, keys = pv, fit.cost.sum(2), u[:, :, 0]
    else:
        v = np.maximum(0.001, fit.mean * (1.0 - fit.mean)).reshape(r, -1)
        c, keys = fit.cost.reshape(r, -1), u.reshape(r, -1)
    groups = min(16, cap // (tape.k * (1 + paired)), v.shape[1])
    order, strata, size = order_for(np.sqrt(v / c), v, c, keys, groups)
    s, f, paid, done, count = _charge(
        tape, cap, 2 * order if paired else order, np.full((r, n), paired)
    )
    z = _residual(s, tape.k, fit)
    z = z.sum(2) if paired else z.reshape(r, -1)
    used = done[:, :, 0] if paired else done.reshape(r, -1)
    labels = (strata + groups * np.arange(r)[:, None]).ravel()
    total = np.bincount(labels, weights=(z * used).ravel()).reshape(r, groups)
    obs = np.bincount(labels, weights=used.ravel()).reshape(r, groups)
    require((obs >= 1).all(), "empty paid stratum")
    est = ((fit.mean * [-1, 1]).sum((1, 2)) + (total * size / obs).sum(1)) / n
    blank = np.full(r, np.nan)
    return Result(est, paid, s, f, blank, blank, count)


def stage(tape, cap, u, ledger=None):
    """Run the original thirteen policies. Opening is identical for every method."""
    require(u.shape[1:] == (tape.n, 2) and (u >= 0).all() and (u < 1).all(), "bad priorities")
    if ledger is None:
        opening_result = _uniform(tape, cap, u)
        return dict.fromkeys(METHODS, opening_result)
    k = tape.k
    prior = tuple(x.astype(np.int16, copy=True) for x in ledger)
    for x in prior:
        require(x.shape == u.shape, "wrong history shape")
        x.setflags(write=False)
    require(
        np.isin(prior[1], [0, 1]).all()
        and (prior[0] >= 0).all()
        and ((prior[0] + prior[1]) <= k).all(),
        "corrupt history",
    )
    fit, pv = posterior(*prior, k)
    group, w, wp = decide(fit, pv, cap)
    flat = replace(fit, cost=np.broadcast_to(fit.cost.mean((1, 2), keepdims=True), fit.cost.shape))
    shared = pooled(*prior, k)

    def standard(model, paired):
        wa = weights(model, "arm")
        return priority(tape, cap, u, model, paired, wa, weights(model, "pair"))

    out = {
        "Mix": priority(tape, cap, u, fit, group, w, wp),
        "PairCov": priority(tape, cap, u, fit, True, w, wp),
        "FlatCost": priority(tape, cap, u, flat, *decide(flat, pv, cap)),
        "ArmJoint": standard(fit, False),
        "PairJoint": standard(fit, True),
        "RollingGate": standard(mixture(*prior, k), False),
        "Pooled": standard(shared, True),
        "ArmStrata": _stratified(tape, cap, u, fit, pv, False),
        "PairStrata": _stratified(tape, cap, u, fit, pv, True),
        "HistJoint": _uniform(tape, cap, u, fit),
        "SRS": _uniform(tape, cap, u),
    }
    # bf_mix.compute: no post-opening residual has yet been available to calibrate.
    a = out["Pooled"]
    obs = paid_pairs(a, shared, k)
    d = fit.mean @ [-1.0, 1.0]
    for method, pred in [
        ("JointFixed", d),
        ("Adaptive", Calibration.empty(len(u)).coefficient()[:, None] * d),
    ]:
        est, _, var = score(pred, *obs, a.paid)
        out[method] = replace(a, estimate=est, variance=var)
    require(set(out) == set(METHODS), "missing control")
    return {m: out[m] for m in METHODS}


def bands(a, tape, cap, u, method, cold):
    k, n = tape.k, tape.n
    census = ((a.successes == k) | (a.failures == 1)).all((1, 2))
    if cold or method in ("SRS", "HistJoint"):
        order = u[:, :, 0].argsort(axis=1, kind="stable")[:, : cap // (2 * k)]
        done = ((a.successes == k) | (a.failures == 1)).all(2)
        require(np.take_along_axis(done, order, axis=1).all(), "unpaid interval prefix")
        obs = np.take_along_axis((a.successes == k).astype(int) @ [-1, 1], order, axis=1)
        return {"Opening": opening(obs, n, census=census, full_delta=a.estimate[census])}
    if np.isnan(a.variance).all():
        return {}
    ans = {"Wald": wald(a.estimate, a.variance)}
    if method == "Mix":
        require(abs(multiplier() - 2.2898345) < 1e-8, "frozen calibration changed")
        ans["Calibrated"] = calibrated(a.estimate, a.variance, n, census=census)
    return ans


INDEX = "panel k base_rate rate scenario window n paths primary".split()
TARGET = "truth pass_a pass_b only_a only_b ff".split()
BILL = "cap prior_cap total_cap new_paid prior_paid total_paid tokens amount_cny prior_tokens prior_cny total_tokens total_cny overspend".split()
STAT = "bias mse mse_x1e6 rmse sign_error rank tied_count ci coverage width abstain".split()
DIAG = (
    "history_empty history_single history_both history_both_pass share_paired interrupted".split()
)
SUMMARY = INDEX + ["method"] + TARGET + STAT + BILL + DIAG + ["archive", "raw_key"]
SCHEMA = {
    "mix_original": SUMMARY,
    "sensitivity": SUMMARY,
    "coverage": INDEX
    + "method ci covered_count coverage coverage_se wilson_low wilson_high width abstain".split(),
    "comparisons": INDEX
    + "control contrast mix_mse control_mse improvement delta se low high family wins".split(),
    "replay_costs": INDEX + ["method"] + BILL,
    "replay_estimated_costs": INDEX
    + ["method", "estimated_cny", "prior_estimated_cny", "total_estimated_cny", "fully_settled"],
    "references": "panel k window n reference".split() + TARGET + ["reads", "tokens", "amount_cny"],
}


def initialize(out=OUT):
    """Missing data produce headers, never a score. Preserve locked results."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    for name, cols in SCHEMA.items():
        dest = out / (name + ".csv")
        if not dest.exists():
            pd.DataFrame(columns=cols).to_csv(dest, index=False)
        else:
            require(list(pd.read_csv(dest, nrows=0)) == cols, "unexpected existing schema")
    status = out / "replay_status.json"
    if not status.exists():
        status.write_text(
            json.dumps(
                dict(
                    status="pending_validated_dual_window",
                    rows=0,
                    paths_completed=0,
                    model_requests=0,
                    method="Mix-original",
                ),
                indent=2,
            )
            + "\n"
        )


def reference(tape):
    won, ff = tape.reference()
    a, b = won.T
    return dict(
        truth=float((b.astype(int) - a).mean()),
        pass_a=a.mean(),
        pass_b=b.mean(),
        only_a=(a & ~b).sum(),
        only_b=(b & ~a).sum(),
        ff=ff.sum(),
    )


def fixed(tape, panel, k, win):
    meta = dict(panel=panel, k=k, window=win, n=tape.n, **reference(tape))
    _, ff = tape.reference()
    tok, cny = tape.costs(ff)
    out = [dict(**meta, reference="FirstFailure", reads=ff.sum(), tokens=tok, amount_cny=cny)]
    out[0]["estimated_cny"] = tape.estimated_cost(ff)
    if (tape.grades >= 0).all():
        visits = np.full_like(ff, k)
        tok, cny = tape.costs(visits)
        out.append(dict(**meta, reference="Full-k", reads=visits.sum(), tokens=tok, amount_cny=cny))
        out[-1]["estimated_cny"] = tape.estimated_cost(visits)
    return out


def contrast(other, loss, family):
    d = other - loss
    se = d.std(ddof=1) / np.sqrt(len(d))
    z = NormalDist().inv_cdf(1 - 0.025 / family)
    center = d.mean()
    return dict(
        mix_mse=loss.mean(),
        control_mse=other.mean(),
        improvement=1 - loss.mean() / other.mean() if other.mean() > 0 else None,
        delta=center,
        se=se,
        low=center - z * se,
        high=center + z * se,
        family=family,
        wins=center - z * se > 0,
    )


def _bill(a, tape, cap, hist=None, prior_cap=0):
    visits = a.successes + a.failures
    require((visits.sum((1, 2)) == a.paid).all() and (a.paid <= cap).all(), "overrun")
    require(np.isin(a.failures, [0, 1]).all() and (visits <= tape.k).all(), "bad failure prefix")
    tok, cny = tape.costs(visits)
    prev, pt, pc = (
        (0.0, 0.0, 0.0) if hist is None else (hist["new_paid"], hist["tokens"], hist["amount_cny"])
    )
    require(prev <= prior_cap, "prior charge")
    bill = dict(
        cap=cap,
        prior_cap=prior_cap,
        total_cap=cap + prior_cap,
        new_paid=a.paid.mean(),
        prior_paid=prev,
        total_paid=a.paid.mean() + prev,
        tokens=tok.mean(),
        amount_cny=cny.mean(),
        prior_tokens=pt,
        prior_cny=pc,
        total_tokens=tok.mean() + pt,
        total_cny=cny.mean() + pc,
        overspend=0,
    )
    return bill, tok, cny


def _ci(band, target):
    lo, hi = band
    require(np.isfinite(lo + hi).all() and (lo <= hi).all(), "invalid confidence interval")
    hit = (lo <= target + 1e-12) & (hi >= target - 1e-12)
    return {
        **coverage_stats(hit.tolist()),
        "width": (hi - lo).mean(),
        "abstain": ((lo <= 1e-12) & (hi >= -1e-12)).mean(),
    }


def _rank(rows):
    values = [x["mse"] for x in rows.values()]
    for row in rows.values():
        row["rank"] = 1 + sum(v < row["mse"] - 1e-15 for v in values)
        row["tied_count"] = sum(abs(v - row["mse"]) <= 1e-15 for v in values)


def setup_list():
    return [(panel, k, b) for panel in ("main", "drop73") for k in KSET for b in RATES] + [
        ("reverse", 10, 30)
    ]


def evaluate(first, second, panel, rate, stream=STREAM, draws=R):
    """Compute one two-window setting in memory. Does not write any results."""
    n, k = first.n, first.k
    require((second.n, second.k) == (n, k) and rate in RATES and k in KSET, "incompatible setting")
    cap = limit(n, k, rate)
    u1 = uniforms(stream, n, k, 0, draws)
    u2 = uniforms(stream, n, k, 10, draws)
    history = stage(first, cap, u1)
    # All policies use the identical paired opening on matched random numbers.
    # No W1 information besides these paid counts enters the W2 design.
    previous = history["Mix"]
    ledger = previous.successes, previous.failures
    for a in history.values():
        require(
            np.array_equal(a.successes, ledger[0]) and np.array_equal(a.failures, ledger[1]),
            "different openings require separate histories",
        )
    next_stage = stage(second, cap, u2, ledger)
    policies = [
        ("carry", "W1", rate, first, u1, history),
        ("carry", "W2", rate, second, u2, next_stage),
        ("restart", "W2", rate, second, u2, stage(second, cap, u2)),
    ]
    if rate == 30:
        policies.append(("fresh", "W2", 60, second, u2, stage(second, limit(n, k, 60), u2)))
    # No reference, token, or money field used until all policy actions are frozen.
    out = {name: [] for name in SCHEMA}
    archive = f"{panel}_k{k}_b{rate}.npz"
    raw = {}
    loss, results = {}, {}
    fit, pv = posterior(*ledger, k)
    chosen = decide(fit, pv, cap)[0]
    raw["mix_pair_bits"] = np.packbits(chosen, axis=1)
    seen = (ledger[0] + ledger[1]) > 0
    diag = dict(
        history_empty=(~seen.any(2)).mean(),
        history_single=(seen.sum(2) == 1).mean(),
        history_both=seen.all(2).mean(),
        history_both_pass=(ledger[0] == k).all(2).mean(),
    )
    is_main = panel == "main" and k == 10 and rate == 30
    base = dict(panel=panel, n=n, k=k, base_rate=rate, paths=draws)
    if rate == 30:
        out["references"] = fixed(first, panel, k, "W1") + fixed(second, panel, k, "W2")
        for ref in out["references"]:
            out["replay_estimated_costs"].append(
                dict(
                    **base,
                    window=ref["window"],
                    scenario="reference",
                    rate=None,
                    primary=False,
                    method=ref["reference"],
                    estimated_cny=ref["estimated_cny"],
                    prior_estimated_cny=0,
                    total_estimated_cny=ref["estimated_cny"],
                    fully_settled=np.isfinite(ref["amount_cny"]),
                )
            )
    for scenario, win, b, tape, u, actions in policies:
        active = win == "W2" and scenario == "carry"
        meta = dict(**base, scenario=scenario, window=win, rate=b, primary=active and is_main)
        label = reference(tape)
        budget = limit(n, k, b)
        expected = min(budget, label["ff"])
        rows = {}
        for m, a in actions.items():
            marked = f"{scenario}_{win}_{m if active else 'opening'}"
            prev = results["carry", "W1"][m] if active else None
            invoice, tok, cny = _bill(a, tape, budget, prev, cap if active else 0)
            require(
                np.isfinite(a.estimate).all() and (a.paid == expected).all(),
                "ledger disagrees with reference",
            )
            error = a.estimate - label["truth"]
            if expected == label["ff"]:
                require((np.abs(error) < 1e-12).all(), "inconsistent census")
                error = np.zeros_like(error)
            loss[scenario, win, m] = error**2
            mse = (error**2).mean()
            sign = (
                (np.sign(a.estimate) != np.sign(label["truth"])).mean() if label["truth"] else None
            )
            ci = bands(a, tape, budget, u, m, not active)
            intervals = {}
            for name, band in ci.items():
                intervals[name] = _ci(band, label["truth"])
                out["coverage"].append(dict(**meta, method=m, ci=name, **intervals[name]))
                raw[marked + "_ci_" + name] = np.column_stack(band)
            if not ci:
                out["coverage"].append(dict(**meta, method=m, ci=None))
            tag = next(reversed(intervals), None)
            stat = intervals.get(tag, {})
            if marked not in raw:
                raw[marked] = np.column_stack(
                    (a.estimate, a.paid, tok, cny, a.variance, a.threshold, a.complete)
                )
                raw[marked + "_ledger"] = (a.successes + 128 * a.failures).astype("u1")
            partial = ((a.successes > 0) & (a.successes < k) & (a.failures == 0)).any((1, 2))
            rows[m] = dict(
                **meta,
                method=m,
                **label,
                **invoice,
                **(diag if active else {}),
                bias=error.mean(),
                mse=mse,
                mse_x1e6=mse * 1e6,
                rmse=np.sqrt(mse),
                sign_error=sign,
                ci=tag,
                coverage=stat.get("coverage"),
                width=stat.get("width"),
                abstain=stat.get("abstain"),
                share_paired=chosen.mean() if active and m == "Mix" else None,
                interrupted=partial.mean(),
                archive=archive,
                raw_key=marked,
            )
            out["replay_costs"].append(dict(**meta, method=m, **invoice))
            est = tape.estimated_cost(a.successes + a.failures)
            prior_est = prev["estimated_cny"] if active else 0.0
            rows[m]["estimated_cny"] = est.mean()
            raw[marked + "_estimated_cny"] = est
            out["replay_estimated_costs"].append(
                dict(
                    **meta,
                    method=m,
                    estimated_cny=est.mean(),
                    prior_estimated_cny=prior_est,
                    total_estimated_cny=est.mean() + prior_est,
                    fully_settled=np.isfinite(invoice["total_cny"]),
                )
            )
        _rank(rows)
        results[scenario, win] = rows
        out["mix_original"].extend(rows.values())
        if active and not is_main:
            out["sensitivity"].extend(rows.values())
        if active:
            for method in METHODS[1:]:
                new = loss[scenario, win, "Mix"]
                old = loss[scenario, win, method]
                family = 12 if is_main else 12 * (len(setup_list()) - 1)
                out["comparisons"].append(
                    dict(
                        **meta,
                        control=method,
                        contrast="control_minus_mix",
                        **contrast(old, new, family),
                    )
                )
    # W1 and W2 have distinct fixed targets. Aggregate their losses, not their labels.
    overall = {}
    overall_meta = dict(**base, rate=rate, scenario="carry", window="both", primary=False)
    for m in METHODS:
        a, b = results["carry", "W1"][m], results["carry", "W2"][m]
        z = (loss["carry", "W1", m] + loss["carry", "W2", m]) / 2
        loss["carry", "both", m] = z
        raw["both_loss_" + m] = z
        overall[m] = dict(
            **overall_meta,
            method=m,
            mse=z.mean(),
            mse_x1e6=z.mean() * 1e6,
            rmse=np.sqrt(z.mean()),
            bias=(a["bias"] + b["bias"]) / 2,
            archive=archive,
            raw_key="both_loss_" + m,
            **{field: b[field] for field in BILL},
        )
    _rank(overall)
    out["mix_original"].extend(overall.values())
    for m in METHODS[1:]:
        out["comparisons"].append(
            dict(
                **overall_meta,
                control=m,
                contrast="both_windows",
                **contrast(
                    loss["carry", "both", m], loss["carry", "both", "Mix"], 12 * len(setup_list())
                ),
            )
        )
    for ctrl in ("restart", "fresh"):
        if (ctrl, "W2") not in results:
            continue
        a, b = results["carry", "W2"]["Mix"], results[ctrl, "W2"]["Mix"]
        if ctrl == "restart":
            require(a["cap"] == b["cap"] and a["new_paid"] == b["new_paid"], "restart mismatch")
        if ctrl == "fresh" and is_main:
            require(a["total_cap"] == b["total_cap"], "fresh cap mismatch")
        family = 2 if is_main else sum(1 + (x[2] == 30) for x in setup_list()) - 2
        out["comparisons"].append(
            dict(
                **base,
                rate=rate,
                scenario="carry",
                window="W2",
                primary=False,
                control=ctrl,
                contrast="budget",
                **contrast(loss[ctrl, "W2", "Mix"], loss["carry", "W2", "Mix"], family),
            )
        )
    return out, raw


def _hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def _write_once(path, data):
    if path.exists():
        require(path.read_bytes() == data, f"frozen {path.name} differs, refusing overwrite")
    else:
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)


def run(out, task_ids, records, drop_id=DROP):
    """Run only after f1_inventory validates provenance; never fill absent suffixes."""
    out = Path(out)
    require(out.resolve() == OUT.resolve(), "F1 results must use the registered directory")
    initialize(out)
    tasks = [json.loads(line) for line in (ROOT / "configs/tasks.jsonl").read_text().splitlines()]
    ids = [x["task_id"] for x in tasks if x["benchmark"] == "streamline" and x["split"] == "eval"]
    require(
        len(set(ids)) == 64 and list(task_ids) == ids and drop_id == DROP and DROP in ids,
        "wrong F1 ids",
    )
    allowed = {(item, arm, t) for item in ids for arm in "AB" for t in range(20)}
    require(set(records) <= allowed, "foreign trial in F1 pool")
    for start in (0, 10):
        window(ids, records, start, 10).reference()
    require(METHODS[0] == "Mix" and len(METHODS) == 13, "wrong registry")
    stamp = sha256(
        json.dumps(
            [(key, records[key]) for key in sorted(records)], sort_keys=True, allow_nan=False
        ).encode()
    ).hexdigest()
    spec = dict(
        stream=STREAM,
        seed_root=55391,
        paths=R,
        starts=[0, 10],
        methods=METHODS,
        cases=setup_list(),
        drop_id=DROP,
        ids=ids,
        records_sha256=stamp,
        source_sha256=_hash_file(Path(__file__)),
        calibration=multiplier(),
        pricing="No substitution: blank amount_cny for unsettled paid paths. Tariff estimates separately in replay_estimated_costs.csv.",
        draws="estimate,reads,tokens,cny,variance,threshold,complete",
        ledger="uint8: successes in lower 7 bits, failure in bit 7",
        directions="B-A in main and drop73, A-B in reverse",
        decisions="abstain when interval includes zero",
    )
    _write_once(out / "replay_lock.json", (json.dumps(spec, indent=2) + "\n").encode())
    path = out / "replay"
    path.mkdir(exist_ok=True)
    tables = {key: [] for key in SCHEMA}
    seals = {}
    with threadpool_limits(1):
        for panel, k, b in setup_list():
            use = [i for i in ids if panel != "drop73" or i != DROP]
            tapes = [window(use, records, start, k, panel == "reverse") for start in (0, 10)]
            frames, raw = evaluate(*tapes, panel, b)
            for key, values in frames.items():
                tables[key].extend(values)
            f = path / f"{panel}_k{k}_b{b}.npz"
            if f.exists():
                with np.load(f, allow_pickle=False) as old:
                    require(set(old.files) == set(raw), "draw schema drift")
                    for key, v in raw.items():
                        np.testing.assert_array_equal(old[key], v)
            else:
                temp = f.with_suffix(".part.npz")
                np.savez_compressed(temp, **raw)
                temp.replace(f)
            seals[f.name] = dict(
                sha256=_hash_file(f),
                w1=str(seed_for(55391, "riskfirst", STREAM, k, 0)),
                w2=str(seed_for(55391, "riskfirst", STREAM, k, 10)),
            )
    frames = {key: pd.DataFrame(tables[key], columns=cols) for key, cols in SCHEMA.items()}
    main = frames["mix_original"].query("primary == True")
    cmp = frames["comparisons"].query("primary == True")
    require(len(main) == 13 and len(cmp) == 12 and cmp.family.eq(12).all(), "incomplete primary")
    for key, df in frames.items():
        dest = out / (key + ".csv")
        data = df.to_csv(index=False).encode()
        if dest.read_bytes() == pd.DataFrame(columns=SCHEMA[key]).to_csv(index=False).encode():
            temp = dest.with_suffix(".tmp")
            temp.write_bytes(data)
            temp.replace(dest)
        else:
            _write_once(dest, data)
        seals[dest.name] = _hash_file(dest)
    status = dict(
        status="complete",
        method="Mix-original",
        paths_per_setting=R,
        settings=len(setup_list()),
        model_requests=0,
        primary_wins_all=bool(cmp.wins.all()),
        files=seals,
    )
    _write_once(out / "replay_manifest.json", (json.dumps(status, indent=2) + "\n").encode())
    (out / "replay_status.json").write_text(json.dumps(status, indent=2) + "\n")
    return frames
