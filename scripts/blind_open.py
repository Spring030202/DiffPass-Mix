from functools import lru_cache
from math import comb
import numpy as np

@lru_cache(maxsize=32)
def counts(n, m):
    """Exact integer tail inversion. Two tails per count and two counts per difference."""
    if not 0 <= m <= n or n <= 0:
        raise ValueError("invalid sample and population sizes")
    den = comb(n, m)
    lower = np.full(m + 1, n + 1, int)
    upper = np.full(m + 1, -1, int)
    pmfs = []
    for total in range(n + 1):
        weights = [comb(total, x) * comb(n - total, m - x) for x in range(m + 1)]
        assert sum(weights) == den
        pmfs.append(weights)
        below = 0
        for x, w in enumerate(weights):
            if 80 * (below + w) >= den and 80 * (den - below) >= den:
                lower[x] = min(lower[x], total)
                upper[x] = max(upper[x], total)
            below += w
    assert (lower <= upper).all() and (np.diff(lower) >= 0).all() and (np.diff(upper) >= 0).all()
    # Check all candidate population counts using the returned integer limits.
    covered = tuple(
        sum(w for x, w in enumerate(weights) if lower[x] <= total <= upper[x])
        for total, weights in enumerate(pmfs)
    )
    if 40 * min(covered) < 39 * den:
        raise ArithmeticError("marginal coverage below 97.5%")
    lower.setflags(write=False)
    upper.setflags(write=False)
    return lower, upper, covered, den

def opening(masked_pairs, n, *, census=False, full_delta=None):
    """Inputs are paid differences B-A in priority order, shape (draws, cap//(2*k)).

    A confirmed census needs the mean of all n observed differences. A missing
    flag defaults to False. Only flagged entries of full_delta are accessed.
    """
    x = np.asarray(masked_pairs)
    if x.ndim != 2 or x.dtype.kind not in "iuf" or not np.isin(x, (-1, 0, 1)).all():
        raise ValueError("expected signed differences in {-1,0,1} with shape (draws,m)")
    if not isinstance(n, (int, np.integer)) or n < 1 or x.shape[1] > n:
        raise ValueError("invalid population size")
    n = int(n)
    lower, upper, *_ = counts(n, x.shape[1])
    plus = (x == 1).sum(1)
    minus = (x == -1).sum(1)
    lo = (lower[plus] - upper[minus]) / n
    hi = (upper[plus] - lower[minus]) / n
    flag = np.broadcast_to(np.asarray(census), lo.shape)
    if flag.dtype.kind != "b":
        raise TypeError("census must be a boolean paid-ledger flag")
    if flag.any():
        if full_delta is None:
            raise ValueError("a confirmed census requires the measured full mean")
        delta = np.asarray(full_delta, dtype=float)
        if delta.shape != (int(flag.sum()),):
            delta = np.broadcast_to(delta, lo.shape)[flag]
        total = np.rint(delta * n)
        if (
            not np.isfinite(delta).all()
            or (np.abs(delta * n - total) > 1e-8).any()
            or (np.abs(total - (plus - minus)[flag]) > n - x.shape[1]).any()
        ):
            raise ValueError("observed census mean inconsistent with paid prefix")
        lo[flag] = hi[flag] = total / n
    return lo, hi
