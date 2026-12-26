"""Single frozen ablation. This is rf_mix.mixed with only the grouping override changed."""

import numpy as np
from diffpass.riskfirst import Result, path
from rf_mix import decide


def protect(s, f):
    return ((s >= 10) & (f == 0)).all(2)


def retained(fit, pairvar, test, cap, u, keep):
    ok, ff = path(test)
    r, n, _ = u.shape
    check, w, wp = decide(fit, pairvar, cap)
    check = check | keep
    mask = np.broadcast_to(check, (r, n))
    weights = np.broadcast_to(w, (r, n, 2)).copy()
    weights[:, :, 0] = np.where(mask, wp, weights[:, :, 0])
    cost = np.broadcast_to(ff, (r, n, 2)).copy()
    cost[:, :, 0] += mask * cost[:, :, 1]
    cost[:, :, 1] *= ~mask
    priority = u / weights
    priority[:, :, 1][mask] = np.inf
    t = priority.reshape(r, -1)
    order = t.argsort(axis=1)
    bill = np.take_along_axis(cost.reshape(r, -1), order, axis=1)
    end = bill.cumsum(1)
    spent = np.minimum(bill, np.maximum(0, cap - end + bill))
    flat = np.empty_like(spent)
    np.put_along_axis(flat, order, spent, axis=1)
    paid = flat.sum(1)
    visits = flat.reshape(r, n, 2)
    visits[:, :, 1] += np.maximum(0, visits[:, :, 0] - ff[:, 0])
    visits[:, :, 0] = np.minimum(visits[:, :, 0], ff[:, 0])
    assert np.all(paid == min(cap, ff.sum())) and np.all(visits <= ff)
    fail = ((visits == ff) & ~ok).astype(np.int16)
    count = np.minimum((end <= cap).sum(1), 2 * n - mask.sum(1))
    tau = np.full(r, np.inf)
    m = np.flatnonzero(count < order.shape[1])
    tau[m] = t[m, order[m, count[m]]]
    p = np.minimum(1, weights * tau[:, None, None])
    z = (ok - fit.mean) * [-1.0, 1.0]
    z = np.broadcast_to(z, (r, n, 2)).copy()
    z[:, :, 0] += mask * z[:, :, 1]
    ht = (priority < tau[:, None, None]) * z / p
    value = ((fit.mean[:, :, 1] - fit.mean[:, :, 0]).sum(1) + ht.sum((1, 2))) / n
    var = ((1 - p) * ht**2).sum((1, 2)) / n**2
    return Result(value, paid, visits - fail, fail, var, tau, count), mask.mean()
