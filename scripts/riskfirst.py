"""Hard-capped priority estimator and a replay-independent paid-read interface.

All persistent statistics are counts from actually observed Bernoulli trials.
A source callback must return one genuine grade, terminating the run on failure.
"""

from dataclasses import dataclass
import numpy as np

GRID = np.array([0.002, 0.04, 0.14, 0.3, 0.5, 0.68, 0.8, 0.9, 0.95, 0.98, 0.995, 0.9998])


@dataclass(frozen=True)
class Forecast:
    mean: np.ndarray
    cost: np.ndarray
    loss: tuple = ()


@dataclass(frozen=True)
class Result:
    estimate: np.ndarray
    paid: np.ndarray
    successes: np.ndarray
    failures: np.ndarray
    variance: np.ndarray
    threshold: np.ndarray
    complete: np.ndarray


def check(condition, why):
    if not condition:
        raise ValueError(why)


def beta(s, f, k):
    """Posterior predictive mean of passing all k, and first-failure price."""
    s, f = np.asarray(s), np.asarray(f)
    check(s.shape == f.shape and s.shape[-1] == 2 and k > 0, "counts shape")
    check(np.min(s) >= 0 and np.min(f) >= 0, "negative counts")
    a = s.astype(float) + 0.5
    z = a + f + 0.5
    visit = np.ones_like(a)
    price = np.zeros_like(a)
    for j in range(k):
        price += visit
        visit *= (a + j) / (z + j)
    return Forecast(visit, price)


def mixture(s, f, k, iterations=8):
    """Penalized EM prior per release and arm, independent across replay draws."""
    s, f = np.asarray(s), np.asarray(f)
    check(s.shape == f.shape and s.ndim in (2, 3) and s.shape[-1] == 2 and k > 0, "counts shape")
    check(np.min(s) >= 0 and np.min(f) >= 0, "negative counts")
    pred = np.empty_like(s, dtype=float)
    cost = np.empty_like(pred)
    trace = np.zeros(iterations + 1)
    n = s.shape[-2]
    q = GRID
    features = np.stack((q**k, (1 - q**k) / (1 - q)), axis=-1)
    for arm in [0, 1]:
        a = s[..., arm].reshape(-1, n)
        b = f[..., arm].reshape(-1, n)
        for start in range(0, len(a), 96):
            ix = slice(start, start + 96)
            logL = a[ix, :, None] * np.log(q) + b[ix, :, None] * np.log1p(-q)
            off = logL.max(-1)
            L = np.exp(logL - off[:, :, None])
            prior = np.full((len(L), 1, len(q)), 1 / len(q))
            # Each observed string contributes its Bernoulli likelihood.
            # An unvisited task contributes exactly one and zero score.
            visited = ((a[ix] + b[ix]) > 0)[:, :, None]
            for step in range(iterations + 1):
                mass = L * prior
                tot = mass.sum(-1, keepdims=True)
                trace[step] -= (np.log(tot[:, :, 0]) + off).sum() + 0.5 * np.log(prior).sum()
                post = mass / tot
                if step < iterations:
                    count = (post * visited).sum(1, keepdims=True) + 0.5
                    prior = count / count.sum(-1, keepdims=True)
            vals = post @ features
            pred.reshape(-1, n, 2)[ix, :, arm] = vals[:, :, 0]
            cost.reshape(-1, n, 2)[ix, :, arm] = vals[:, :, 1]
    check(np.max(np.diff(trace), initial=0) < 1e-7 * max(1, len(a)), "EM loss increased")
    return Forecast(pred, cost, tuple(trace / s.size))


def weights(model, mode="arm", cost_weight=True, floor=0.001):
    check(mode in ("arm", "pair"), "unit")
    h, c = model.mean, model.cost
    v = np.maximum(floor, h * (1 - h))
    if mode == "pair":
        v, c = v.sum(-1), c.sum(-1)
    w = np.sqrt(v / c if cost_weight else v)
    check(np.isfinite(w).all() and w.min() > 0, "bad priorities")
    return w


def layout(model, u, mode, cost_weight, floor):
    """Only predictions and previously unused independent random numbers enter here."""
    u = np.asarray(u)
    r, n, m = u.shape
    check(
        m == 2 and model.mean.shape[-2:] == (n, 2) and 0 <= u.min() and u.max() < 1, "uniform keys"
    )
    w = weights(model, mode, cost_weight, floor)
    keys = u if mode == "arm" else u[:, :, 0]
    w = np.broadcast_to(w, keys.shape).reshape(r, -1)
    t = keys.reshape(r, -1) / w
    order = t.argsort(axis=1, kind="stable")
    return w, t, order


def path(y):
    check(
        y.ndim == 3 and y.shape[1] == 2 and y.dtype == bool and not np.ma.is_masked(y),
        "real bool pool",
    )
    ok = y.all(2)
    return ok, np.where(ok, y.shape[-1], 1 + y.argmin(2))


def charge(ff, ok, order, cap, paired):
    """Pay even for an interrupted item. A within-pair read always precedes B."""
    r, n = len(order), len(ok)
    amount = ff.sum(1) if paired else ff.ravel()
    c = amount[order]
    end = c.cumsum(1)
    spent = np.minimum(c, np.maximum(0, cap - end + c))
    visits = np.empty_like(order)
    np.put_along_axis(visits, order, spent, axis=1)
    if paired:
        a = np.minimum(ff[:, 0], visits)
        visits = np.stack((a, visits - a), axis=-1)
    else:
        visits = visits.reshape(r, n, 2)
    fail = ((visits == ff) & ~ok).astype(np.int16)
    return visits - fail, fail, (end <= cap).sum(1), visits.sum((1, 2))


def evaluate(model, y, budget, u, mode="arm", cost_weight=True, floor=0.001, control=True):
    """Fast retrospective evaluation. The online equivalent is execute()."""
    ok, ff = path(y)
    n, _, k = y.shape
    check(
        isinstance(budget, (int, np.integer)) and budget >= 2 * k * (1 + (mode == "pair")),
        "need room for two units",
    )
    w, t, order = layout(model, u, mode, cost_weight, floor)
    r = len(u)
    s, f, count, paid = charge(ff, ok, order, budget, mode == "pair")
    threshold = np.full(r, np.inf)
    m = np.flatnonzero(count < order.shape[1])
    threshold[m] = t[m, order[m, count[m]]]
    check(np.min(threshold) > 0, "degenerate random threshold")
    p = np.minimum(1.0, w * threshold[:, None])
    h = model.mean if control else np.zeros_like(model.mean)
    base = (h[..., 1] - h[..., 0]).sum(-1)
    # Only a fully paid unit contributes a correction. Interrupted prefixes
    # can be used in later windows but never to change this window's design.
    done = (s + f) == ff
    if mode == "pair":
        resid = ok.astype(float) - h
        z = (resid[..., 1] - resid[..., 0]) * done.all(-1)
    else:
        z = ((ok.astype(float) - h) * [-1.0, 1.0] * done).reshape(r, -1)
    delta = z / p
    check(np.all(paid == min(budget, int(ff.sum()))), "billing")
    return Result(
        (base + delta.sum(-1)) / n,
        paid,
        s,
        f,
        ((1 - p) * delta**2).sum(-1) / n**2,
        threshold,
        count,
    )


def uniform(model, y, budget, u):
    """Paired uniform random complete-prefix control, with optional prediction."""
    ok, ff = path(y)
    check(budget >= 2 * y.shape[-1], "insufficient budget")
    order = u[:, :, 0].argsort(axis=1, kind="stable")
    s, f, count, paid = charge(ff, ok, order, budget, True)
    d = ok.astype(float) @ np.array([-1.0, 1.0])
    mu = np.zeros_like(d) if model is None else model.mean[..., 1] - model.mean[..., 0]
    completed = ((s + f) == ff).all(-1)
    estimate = np.mean(mu, axis=-1) + ((d - mu) * completed).sum(1) / count
    empty = np.full(len(u), np.nan)
    return Result(estimate, paid, s, f, empty, empty, count)


def execute(model, k, budget, u, read, mode="arm", cost_weight=True, floor=0.001, control=True):
    """One online decision. read(task, arm, trial) exposes exactly one paid bit.

    The current labels and their prices are unknown when the order is formed.
    A missing or non-boolean label aborts the window without a point estimate.
    """
    check(
        model.mean.ndim == 2
        and k >= 1
        and isinstance(budget, (int, np.integer))
        and budget >= 2 * k * (1 + (mode == "pair")),
        "bad inputs",
    )
    w, t, order = layout(model, np.asarray(u)[None], mode, cost_weight, floor)
    h = model.mean if control else np.zeros_like(model.mean)
    n = len(h)
    s = np.zeros_like(h, dtype=int)
    f = np.zeros_like(s)
    paid = 0
    completed = []
    threshold = np.inf
    for idx in order[0]:
        targets = [(idx, 0), (idx, 1)] if mode == "pair" else [divmod(idx, 2)]
        residual = 0.0
        for i, a in targets:
            for j in range(k):
                if paid >= budget:
                    threshold = t[0, idx]
                    break
                bit = read(int(i), int(a), j)
                check(isinstance(bit, (bool, np.bool_)), "missing or invalid grade")
                paid += 1
                if bit:
                    s[i, a] += 1
                else:
                    f[i, a] += 1
                    break
            if np.isfinite(threshold):
                break
            residual += (2 * a - 1) * ((s[i, a] == k) - h[i, a])
        if np.isfinite(threshold):
            break
        completed.append((idx, residual))
    check(threshold > 0, "degenerate random threshold")
    value = (h[:, 1] - h[:, 0]).sum()
    variance = 0.0
    for idx, residual in completed:
        p = min(1.0, w[0, idx] * threshold)
        value += residual / p
        variance += (1 - p) * (residual / p) ** 2
    return Result(value / n, paid, s, f, variance / n**2, threshold, len(completed))


def bivariate(train, k, steps=12):
    """Regularize joint mixing distribution towards its product marginals."""
    check(train.ndim == 3 and train.shape[1] == 2 and train.dtype == bool, "historical grades")
    count = train.sum(-1)
    fail = train.shape[-1] - count
    q = GRID
    logl = count[..., None] * np.log(q) + fail[..., None] * np.log1p(-q)
    like = np.exp(logl - logl.max(-1, keepdims=True))
    prior = np.full((2, len(q)), 1 / len(q))
    for _ in range(8):
        z = like * prior
        a = (z / z.sum(-1, keepdims=True)).sum(0) + 0.5
        prior = a / a.sum(-1, keepdims=True)
    likelihood = like[:, 0, :, None] * like[:, 1, None, :]
    marginal = prior[0, :, None] * prior[1, None, :]
    pi = marginal
    loss = []
    strength = 12.0
    for i in range(steps + 1):
        mass = likelihood * pi
        norm = mass.sum((1, 2), keepdims=True)
        loss.append(
            -(np.log(norm).sum() + logl.max(-1).sum() + strength * (marginal * np.log(pi)).sum())
            / len(train)
        )
        post = mass / norm
        if i < steps:
            pi = (post.sum(0) + strength * marginal) / (len(train) + strength)
    check(np.max(np.diff(loss)) < 1e-9, "joint EM error")
    marg = np.stack((post.sum(2), post.sum(1)), axis=1)
    h = marg @ (q**k)
    cost = marg @ ((1 - q**k) / (1 - q))
    return Forecast(h, cost, tuple(loss))
