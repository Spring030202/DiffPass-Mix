"""Scoring-only decomposition of the frozen Mix and shrinkage risks on real tapes."""

import csv
import io
import json
import sys
from hashlib import sha256

import numpy as np
import pandas as pd
from mix_independent_run import OUT, ROOT, verify, sha, f, deny, centered, variants
from mix_cost_integral import posthoc

DEST = OUT.parent / "mix_pair_audit"
K = 10


def source(name, rate):
    if name == "f1_002":
        payload = (ROOT / "data/prefixes_2.csv").read_bytes()
        assert sha256(payload).hexdigest() == "4c09085cb72cb85a21956ce5304debd423d8793e7c92d499a0344a2773edf615"
        g = np.full((64, 2, 20), -1, dtype=np.int8)
        for row in csv.DictReader(io.StringIO(payload.decode())):
            g[int(row["task_index"]), "AB".index(row["arm"]), int(row["trial"])] = int(
                row["passed"]
            )
        path = ROOT / "outputs/mix_cost_v1/center" / f"main_2_k10_b{rate}.npz"
        return g, path, "mix_r_center_v1_main", 20000
    path = OUT / "pools" / (name + ".npy")
    assert sha(path) == json.loads((OUT / "admission.json").read_text())["pools"][name]["hash"]
    return (
        np.load(path, allow_pickle=False),
        OUT / "draws" / f"{name}_0_{rate}.npz",
        f"mix_i1_{name}_0",
        10000,
    )


def terms(y, cost, cap, u, design, fit, fraction, res):
    # Post-hoc only: fix other priorities and marginalize the uniform key of each unit.
    pairs, w, wp = design
    r, n, _ = w.shape
    active = np.ones_like(u, dtype=bool)
    active[:, :, 1] = ~pairs
    v = w.copy()
    v[:, :, 0] = np.where(pairs, wp, v[:, :, 0])
    key = np.where(active, u / v, np.inf).reshape(r, -1)
    sizes = np.broadcast_to(cost, w.shape).copy()
    sizes[:, :, 0] += pairs * cost[:, 1]
    sizes[:, :, 1] *= ~pairs
    sizes = sizes.reshape(r, -1)
    perm = key.argsort(axis=1, kind="stable")
    ksort = np.take_along_axis(key, perm, axis=1)
    csort = np.take_along_axis(sizes, perm, axis=1).cumsum(axis=1)
    tau = np.broadcast_to(res.threshold[:, None], key.shape)
    # For a noncompletion, crossing at cap-C_i occurs before i. All possible
    # single and paired costs are integers between 1 and 2k.
    leave = tau.copy()
    for c in np.unique(sizes[sizes > 0]):
        ii, jj = np.where((sizes == c) & (key >= tau))
        cross = (csort <= cap - c).sum(1)
        leave[ii, jj] = ksort[ii, cross[ii]]
    p = np.minimum(1.0, v * leave.reshape(v.shape))
    lam = np.where(active, (1.0 - p) / p, 0.0) * 1e6 / n**2

    def paired(z):
        signed = z * [-1.0, 1.0]
        signed[:, :, 0] += pairs * signed[:, :, 1]
        signed[:, :, 1] *= ~pairs
        return signed

    D = paired(np.broadcast_to(y, w.shape))
    h = paired(fit.mean)
    d = fraction[:, None, None]
    loss = lam * (D - h) ** 2
    shrink = lam * (D - (1 - d) * h) ** 2
    shift = shrink - loss
    add = lam * 2 * d * D * h
    sub = lam * d * (2 - d) * h**2
    np.testing.assert_allclose(shift, add - sub, rtol=1e-9, atol=1e-10)
    axis = (1, 2)
    return {
        k: v.sum(axis)
        for k, v in dict(
            risk=loss,
            shrunk=shrink,
            change=shift,
            zero_contribution=shift * (D == 0),
            nonzero_contribution=shift * (D != 0),
            alignment=add,
            prediction=sub,
        ).items()
    }


def examine(name, rate):
    data, path, stream, count = source(name, rate)
    x, y = [f.Window(data[:, :, i : i + K]) for i in (0, 10)]
    cap = f.limit(x.n, K, rate)
    rng = [np.random.default_rng(f.seed_for(55391, "riskfirst", stream, K, i)) for i in (0, K)]
    results = []
    with np.load(path, allow_pickle=False) as archive:
        suffix = "_err" if name == "f1_002" else "_est"
        stored = {m: archive[m + suffix] for m in ("Mix", "Mix-R", "Mix-R (shrink)")}
    for start in range(0, count, 1000):
        u, v = (g.random((1000, x.n, 2)) for g in rng)
        a = f.stage(x, cap, u)["Mix"]
        hist = (a.successes, a.failures)
        name_r, fit, design = next(variants(*hist, K, cap))
        reduced, fraction = centered(*hist, K, fit)
        _, pv = f.posterior(*hist, K)
        original = f.decide(fit, pv, cap)
        methods = {
            "Mix": (fit, original),
            name_r: (fit, design),
            "Mix-R (shrink)": (reduced, design),
        }
        paid = {m: f.priority(y, cap, v, h, *z) for m, (h, z) in methods.items()}
        # Reference access only after the decisions and reads above.
        truth, cost = y.reference()
        base = (truth.astype(float) @ [-1, 1]).mean() if name == "f1_002" else 0.0
        details = terms(truth, cost, cap, v, design, fit, fraction, paid[name_r])
        for m, col in [("Mix", "original"), (name_r, "risk"), ("Mix-R (shrink)", "shrunk")]:
            np.testing.assert_allclose(
                paid[m].estimate - base, stored[m][start : start + 1000], atol=2e-14, rtol=0
            )
            exact = posthoc(truth, cost, cap, v, *methods[m], paid[m])["integrated"]
            if m == "Mix":
                details[col] = exact
            else:
                np.testing.assert_allclose(details[col], exact, rtol=1e-10, atol=1e-10)
        details["gate"] = fraction > 0
        details["paired_share"] = design[0].mean(1)
        details["tilt_change"] = details["risk"] - details["original"]
        results.append(pd.DataFrame(details))
    df = pd.concat(results, ignore_index=True)
    return dict(
        pool=name,
        rate=rate,
        paths=count,
        **df.mean().to_dict(),
        tilt_change_mcse=df.tilt_change.sem(),
        change_mcse=df.change.sem(),
    )


if __name__ == "__main__":
    verify()
    sys.addaudithook(deny)
    with f.threadpool_limits(limits=1):
        rows = []
        for pool in ["aime26", "hmmt-nov-2025", "f1_002"]:
            for rate in [10, 15, 20]:
                row = examine(pool, rate)
                rows.append(row)
                print(pool, rate, round(row["risk"], 6), round(row["change"], 6), flush=True)
        pd.DataFrame(rows).to_csv(DEST / "risk.csv", index=False)
