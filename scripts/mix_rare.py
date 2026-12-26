"""Exploratory Mix-R. Only the paid opening ledger is visible at design time."""

from dataclasses import replace

import numpy as np

from rf_joint import posterior
from rf_mix import decide


def sparse(s, k):
    """At most one fully passed task-arm across the paid opening."""
    return (s == k).sum(axis=(1, 2)) <= 1


def variants(s, fail, k, cap):
    """Yield the priority-only change, a zero-center ablation, and an ungated tilt."""
    if (
        s.shape != fail.shape
        or s.ndim != 3
        or s.shape[2] != 2
        or k <= 0
        or not np.isin(fail, [0, 1]).all()
        or not (s >= 0).all()
        or not (s + fail <= k).all()
        or ((s + fail).sum((1, 2)) > cap).any()
    ):
        raise ValueError("invalid paid opening")
    fit, pv = posterior(s, fail, k)
    original = decide(fit, pv, cap)
    avg = fit.cost.mean((1, 2), keepdims=True)
    flat = replace(fit, cost=np.broadcast_to(avg, fit.cost.shape))
    group, w, wp = decide(flat, pv, cap)
    ratio = fit.cost / avg
    tilted = (group, w * np.sqrt(ratio), wp * np.sqrt(ratio.mean(2)))
    gate = sparse(s, k)
    design = tuple(
        np.where(gate.reshape((-1,) + (1,) * (a.ndim - 1)), b, a)
        for a, b in zip(original, tilted, strict=True)
    )
    yield "Mix-R", fit, design
    zero = replace(fit, mean=np.where(gate[:, None, None], 0.0, fit.mean))
    yield "Mix-R0", zero, design
    yield "Tilt", fit, tilted
