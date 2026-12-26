"""Audit completed I1 tables and independently reconstruct the AIME stratified control."""

import json
import sys
from statistics import NormalDist
import pandas as pd
import numpy as np
from mix_independent_run import verify, OUT, LOCK, f, jobs, BOTH, METHODS, FAMILY, sha, deny


def same(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)


def data_checks():
    verify()
    admission = json.loads((OUT / "admission.json").read_text())
    assert (
        sha(LOCK)
        == admission["lock"]
        == "602cfbdce0386444504fb62c71b26977cfc022b45555257589d3adf4738816c1"
    )
    dfs = [pd.read_csv(OUT / name) for name in ["metrics.csv", "comparisons.csv"]]
    assert [len(d) for d in dfs] == [len(list(jobs())) * 15, len(list(jobs())) * 26]
    summary = []
    for name, pos, rate, r in jobs():
        a, b = (d[(d.pool == name) & (d.offset == pos) & (d.rate == rate)] for d in dfs)
        assert len(a) == len(METHODS) and set(a.method) == set(METHODS)
        assert len(b) == 26 and len(b.drop_duplicates(["candidate", "control"])) == 26
        path = OUT / "pools" / (name + ".npy")
        assert sha(path) == admission["pools"][name]["hash"]
        y = np.load(path, allow_pickle=False)
        n = len(y)
        cap = round(20 * n * rate / 100)
        full = []
        for s in [pos, pos + 10]:
            t = y[:, :, s : s + 10]
            assert t.shape == (n, 2, 10)
            full.append(int((1 + t[:, :, :9].cumprod(2).sum(2)).sum()))
        ref = (t.sum(2) == 10).sum(0)
        truth = (ref[1] - ref[0]) / n
        assert (a.cap == cap).all() and (a.all_A == ref[0]).all() and (a.all_B == ref[1]).all()
        same(a.truth, truth)
        result = OUT / "draws" / f"{name}_{pos}_{rate}.npz"
        with np.load(result, allow_pickle=False) as data:
            assert (data["prior"] == min(cap, full[0])).all()
            gate = data["gate"]
            assert np.array_equal(gate, data["w1_full"] <= 1)
            assert (a.gate_count == gate.sum()).all()
            losses = {}
            for row in a.itertuples():
                m = row.method
                est = data[m + "_est"]
                assert len(est) == r and (data[m + "_paid"] == min(cap, full[1])).all()
                if m in BOTH:
                    np.testing.assert_array_equal(est[~gate], data["Mix_est"][~gate])
                if cap >= full[1]:
                    same(est, truth)
                    est[:] = truth
                err = est - truth
                losses[m] = err**2 * 1e6
                same(row.mse, losses[m].mean())
                same(row.rmse_pp, 100 * np.sqrt((err**2).mean()))
                same(row.bias_pp, 100 * err.mean())
                same(row.missed, data[m + "_miss"].mean())
                if m in BOTH:
                    v = data[m + "_var"]
                    half = (
                        np.zeros(r)
                        if cap >= full[1]
                        else 2.2898344990857575 * np.maximum(1 / n, np.sqrt(v))
                    )
                    same(row.cal_cov, ((est - half <= truth) & (truth <= est + half)).mean())
                    same(row.cal_width_pp, 2 * half.mean() * 100)
            assert np.array_equal(data[BOTH[0] + "_miss"], data[BOTH[1] + "_miss"])
            best = min(f.METHODS, key=lambda m: losses[m].mean())
            alpha = FAMILY if pos == 0 and rate in [15, 20] else 1
            for item in b.itertuples():
                assert item.best == best and item.family == alpha
                diff = losses[item.control] - losses[item.candidate]
                radius = NormalDist().inv_cdf(1 - 0.025 / alpha) * np.std(diff, ddof=1) / np.sqrt(r)
                same(
                    [item.delta, item.low, item.high],
                    [diff.mean(), diff.mean() - radius, diff.mean() + radius],
                )
                assert bool(item.wins) == bool(diff.mean() - radius > 0)
            for m in BOTH:
                match = b[b.candidate == m]
                q = match.loc[match.control == best].iloc[0]
                loss = losses[m].mean()
                summary.append(
                    dict(
                        pool=name,
                        offset=pos,
                        rate=rate,
                        independent=name != "imo-answerbench",
                        primary=pos == 0 and rate in [15, 20],
                        paths=r,
                        method=m,
                        census=full[1] <= cap,
                        gate_count=gate.sum(),
                        truth_pp=truth * 100,
                        baseline=best,
                        baseline_mse=q.control_mse,
                        mse=loss,
                        delta=q.delta,
                        low=q.low,
                        high=q.high,
                        verdict="win"
                        if match.wins.all()
                        else (
                            "tie"
                            if q.control_mse == loss
                            else ("worse" if q.high < 0 else "unresolved")
                        ),
                        raw_sha256=sha(result),
                    )
                )
    pd.DataFrame(summary).to_csv(OUT / "audit.csv", index=False)
    return dict(
        cells=len(summary) // 2,
        methods=len(dfs[0]),
        contrasts=len(dfs[1]),
        paths=sum(j[3] for j in jobs()),
    )


def aime():
    # AIME-20 has a complete opening. Rebuild strata independently without
    # calling order_for, _charge or _stratified. W2 enters only the scoring replay.
    x, y = np.split(np.load(OUT / "pools/aime26.npy")[:, :, :20], 2, axis=2)
    n = len(x)
    cap = 120
    groups = 6
    costs = 1 + x[:, :, :9].cumprod(2).sum(2)
    assert costs.sum() == cap
    fails = (~x.all(2)).astype(np.int16)
    fit, pv = f.posterior((costs - fails)[None], fails[None], 10)
    cost = fit.cost[0].sum(1)
    rank = np.argsort(-np.sqrt(pv[0] / cost), kind="stable")
    bucket = rank.reshape(groups, -1)
    size = bucket.shape[1]
    mass = size**2 * pv[0, bucket].sum(1) / cost[bucket].sum(1)
    sequence = sorted([(j * (j + 1) / mass[h], h, j) for h in range(groups) for j in range(size)])
    rng = f.uniforms("mix_i1_aime26_0", n, 10, 10, 10000)[:, :, 0]
    design = np.argsort(rng[:, bucket], axis=2)
    order = np.stack([bucket[h, design[:, h, j]] for _, h, j in sequence], axis=1)
    # Compare with the archived estimates after priority queues are fixed.
    spent = (1 + y[:, :, :9].cumprod(2).sum(2)).sum(1)
    include = spent[order].cumsum(1) <= cap
    accepted = np.zeros_like(include)
    np.put_along_axis(accepted, order, include, axis=1)
    value = y.all(2).astype(float) @ [-1, 1]
    pred = fit.mean[0] @ [-1.0, 1.0]
    estimates = np.full(len(order), pred.mean())
    for idx in bucket:
        ok = accepted[:, idx]
        assert ok.any(1).all()
        estimates += size / n * (ok @ (value - pred)[idx]) / ok.sum(1)
    with np.load(OUT / "draws/aime26_0_20.npz") as data:
        same(estimates, data["PairStrata_est"])
        miss = ~accepted @ y.all(2).sum(1)
        np.testing.assert_array_equal(miss, data["PairStrata_miss"])
    return dict(
        test="AIME 2026 20% PairStrata",
        paths=len(rng),
        opening=int(costs.sum()),
        nonzero_tasks=int((value != 0).sum()),
        missed_positive_arms=int(miss.sum()),
        mse=float(((estimates - value.mean()) ** 2).mean() * 1e6),
    )


if __name__ == "__main__":
    sys.addaudithook(deny)
    result = dict(tables=data_checks(), reconstruction=aime(), lock=sha(LOCK))
    print(result)
    (OUT / "checks.json").write_text(json.dumps(result, indent=2) + "\n")
