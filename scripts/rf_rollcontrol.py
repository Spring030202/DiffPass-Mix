import numpy as np

def order_for(w, v, c, u, groups):
    # Use equally sized strata of sorted score, including any remainder.
    r, m = w.shape
    rank = np.argsort(-w, axis=1, kind="stable")
    which = np.arange(m) * groups // m
    starts = np.flatnonzero(np.r_[True, np.diff(which) > 0])
    size = np.bincount(which)

    def sort(x):
        return np.take_along_axis(x, rank, axis=1)

    vg = np.add.reduceat(sort(v), starts, axis=1)
    cg = np.add.reduceat(sort(c), starts, axis=1)
    mass = size**2 * vg / cg
    prior = np.arange(m) - starts[which]
    sequence = np.argsort((prior * (prior + 1)) / mass[:, which], axis=1, kind="stable")
    indices = np.argsort(which + sort(u), axis=1)
    order = np.take_along_axis(rank, np.take_along_axis(indices, sequence, axis=1), axis=1)
    strata = np.empty_like(order)
    np.put_along_axis(strata, rank, np.broadcast_to(which, (r, m)), axis=1)
    return order, strata, size
