"""Offline two-window stress test of Mix-R on four previously analysed English banks."""

from hashlib import sha256

import numpy as np
import pandas as pd

import f1_replay as f
from mix_rare import sparse, variants

OUT = f.ROOT / "outputs/mix_cost_v1/external"
INPUT = f.ROOT / "outputs/english"
POOLS = ("olym_r1_en", "olym_qwen_en", "gpqa_r1", "gpqa_qwen")
RATES = (20, 10)
K, R = 10, 2000
CANDIDATES = ("Mix-R", "Mix-R0", "Tilt")
STREAM = "mix_r_check_v1_external_"


def load(name):
    """Verify the frozen archive before exposing two disjoint windows."""
    p = INPUT / "inputs" / (name + ".npz")
    digest = sha256(p.read_bytes()).hexdigest()
    entry = f"{digest}  {p.relative_to(f.ROOT).as_posix()}"
    f.require(entry in (INPUT / "protocol.sha256").read_text().splitlines(), "input hash")
    with np.load(p, allow_pickle=False) as pool:
        y, ids = pool["y"], pool["ids"]
    n, length = (200, 64) if name.startswith("olym") else (198, 128)
    f.require(y.shape == (n, 2, length) and y.dtype == bool, "incomplete pool")
    f.require(ids.shape == (n,) and len(set(ids)) == n, "duplicate task")
    y.setflags(write=False)
    return f.Window(y[:, :, :K]), f.Window(y[:, :, K : 2 * K]), digest


def evaluate(pool, rate, w1, w2, digest):
    cap = f.limit(w1.n, K, rate)
    stream = STREAM + pool
    u, v = (f.uniforms(stream, w1.n, K, i, R) for i in (0, K))
    first = f.stage(w1, cap, u)["Mix"]
    ledger = first.successes, first.failures
    for x in ledger:
        x.setflags(write=False)
    full = (first.successes == K).sum((1, 2))
    gate = sparse(first.successes, K)
    np.testing.assert_array_equal(gate, full <= 1)
    out = f.stage(w2, cap, v, ledger)
    for method, fit, design in variants(*ledger, K, cap):
        f.require(method in CANDIDATES and method not in out, "unknown or duplicate rule")
        out[method] = f.priority(w2, cap, v, fit, *design)
    f.require(set(out) == set(f.METHODS + CANDIDATES), "missing controls")
    # Both estimates and read ledgers must obey the switch on every single path.
    for field in ("estimate", "successes", "failures"):
        for subset, baseline, methods in [
            (~gate, "Mix", ("Mix-R", "Mix-R0")),
            (gate, "Tilt", ("Mix-R",)),
        ]:
            for method in methods:
                np.testing.assert_array_equal(
                    getattr(out[method], field)[subset], getattr(out[baseline], field)[subset]
                )
        if field != "estimate":
            np.testing.assert_array_equal(
                getattr(out["Mix-R0"], field), getattr(out["Mix-R"], field)
            )

    # Only the scoring step sees the full-bank labels, stopping positions and true difference.
    label, ff = w2.reference()
    ref = f.reference(w2)
    truth = ref["truth"]
    f.require((first.paid == min(cap, f.reference(w1)["ff"])).all(), "opening ledger")
    meta = dict(
        pool=pool,
        rate=rate,
        k=K,
        n=w2.n,
        paths=R,
        cap=cap,
        w1_paid=first.paid.mean(),
        triggers=gate.sum(),
        trigger_rate=gate.mean(),
        w1_zero=(full == 0).sum(),
        w1_one=(full == 1).sum(),
        w1_min_full=full.min(),
        w1_mean_full=full.mean(),
        **ref,
    )
    loss, rows, paired = {}, [], []
    raw = dict(
        w1_full=full,
        w1_paid=first.paid,
        truth=truth,
        cap=cap,
        stream=stream,
        sha256=digest,
        methods=list(out),
    )
    for method, result in out.items():
        f.require((result.paid == min(cap, ff.sum())).all(), "incorrect charge")
        f.require(np.isfinite(result.estimate).all(), "invalid estimate")
        f.require(((result.successes + result.failures) <= ff).all(), "read beyond failure")
        err = result.estimate - truth
        loss[method] = err**2 * 1e6
        miss = (label & (result.successes != K)).sum((1, 2))
        raw[method + "_estimate"] = result.estimate
        raw[method + "_paid"] = result.paid
        raw[method + "_miss"] = miss
        rows.append(
            dict(
                **meta,
                method=method,
                mse_x1e6=loss[method].mean(),
                bias=err.mean(),
                variance_x1e6=err.var() * 1e6,
                abs_err_p95_pp=np.quantile(abs(err), 0.95) * 100,
                mean_paid=result.paid.mean(),
                max_paid=result.paid.max(),
                overrun=(result.paid > cap).sum(),
                miss_paths=(miss > 0).sum(),
                miss_arms=miss.sum(),
                mse_miss_x1e6=loss[method][miss > 0].sum() / R,
            )
        )
    mse = {m: x.mean() for m, x in loss.items()}
    best = min(f.METHODS, key=mse.get)
    for candidate in CANDIDATES:
        for control in f.METHODS:
            # Positive differences are worse for the candidate. Intervals are descriptive only.
            d = loss[candidate] - loss[control]
            se = d.std(ddof=1) / np.sqrt(R)
            paired.append(
                dict(
                    pool=pool,
                    rate=rate,
                    candidate=candidate,
                    control=control,
                    delta_x1e6=d.mean(),
                    mc_se=se,
                    mc_low=d.mean() - 1.96 * se,
                    mc_high=d.mean() + 1.96 * se,
                    excess_pct=(100 * d.mean() / mse[control] if mse[control] > 0 else np.nan),
                )
            )
    summary = dict(
        **meta,
        best=best,
        best_mse=mse[best],
        **{m: mse[m] for m in ("Mix", "FlatCost") + CANDIDATES},
    )
    for row in paired:
        for key, control in (("mix", "Mix"), ("best", best)):
            if row["control"] == control:
                summary[f"{row['candidate']}_vs_{key}_pct"] = row["excess_pct"]
    np.savez_compressed(OUT / f"{pool}_{rate}.npz", **raw)
    return rows, paired, summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    methods, contrasts, cells = [], [], []
    with f.threadpool_limits(limits=1):
        for pool in POOLS:
            windows = load(pool)
            for rate in RATES:
                rows, paired, summary = evaluate(pool, rate, *windows)
                methods.extend(rows)
                contrasts.extend(paired)
                cells.append(summary)
                print(
                    pool,
                    rate,
                    summary["triggers"],
                    summary["best"],
                    summary["Mix-R_vs_mix_pct"],
                    summary["Tilt_vs_mix_pct"],
                    flush=True,
                )
    for table, data in [("methods", methods), ("paired", contrasts), ("summary", cells)]:
        pd.DataFrame(data).to_csv(OUT / f"{table}.csv", index=False)


if __name__ == "__main__":
    main()
