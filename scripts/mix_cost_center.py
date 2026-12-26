"""One post-hoc shrinkage ablation, new draws, no new selection or fitting."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
import pandas as pd
import f1_replay as f
from mix_cost_research import load, OUT
from mix_cost_validate import groups, BLOCK
from mix_rare import variants, sparse

NAME = "Mix-R (shrink)"
DEST = OUT / "center"


def centered(s, fail, k, fit):
    resolved = ((fail == 1) | (s == k)).mean((1, 2))
    fraction = np.where(sparse(s, k), resolved, 0.0)
    return replace(fit, mean=fit.mean * (1.0 - fraction[:, None, None])), fraction


def evaluate(job):
    pair, k, rate, panel, reps = job
    ids = groups()
    mask = None
    if panel.startswith("omit"):
        mask = (ids.number != int(panel[4:])).to_numpy()
    if panel.startswith("fold"):
        mask = (ids.fold == int(panel[-1])).to_numpy()
    x, y = load(pair, k, mask)
    n = y.n
    cap = f.limit(n, k, rate)
    stream = "mix_r_center_v1_" + panel
    rngs = [np.random.default_rng(f.seed_for(55391, "riskfirst", stream, k, i)) for i in (0, 10)]
    store = {}
    with f.threadpool_limits(limits=1):
        for _ in range(reps // BLOCK):
            u, v = (g.random((BLOCK, n, 2)) for g in rngs)
            opening = f.stage(x, cap, u)["Mix"]
            hist = opening.successes, opening.failures
            methods = f.stage(y, cap, v, hist)
            for name, fit, design in variants(*hist, k, cap):
                if name == "Tilt":
                    continue
                methods[name] = f.priority(y, cap, v, fit, *design)
                if name == "Mix-R":
                    modified, fraction = centered(*hist, k, fit)
                    methods[NAME] = f.priority(y, cap, v, modified, *design)
            c = methods[NAME]
            for ref in ("Mix-R", "Mix-R0"):
                for prop in ("paid", "failures", "successes", "threshold"):
                    np.testing.assert_array_equal(getattr(c, prop), getattr(methods[ref], prop))
            expected = (1 - fraction) * methods["Mix-R"].estimate + fraction * methods[
                "Mix-R0"
            ].estimate
            np.testing.assert_allclose(c.estimate, expected, rtol=0, atol=2e-15)
            win, ff = y.reference()
            truth = (win.astype(float) @ [-1, 1]).mean()
            data = {"shrinkage": fraction, "gate": sparse(opening.successes, k)}
            for method, a in methods.items():
                f.require((a.paid == min(cap, ff.sum())).all(), "budget mismatch")
                err = a.estimate - truth
                if cap >= ff.sum():
                    np.testing.assert_allclose(err, 0.0, rtol=0, atol=2e-15)
                    err[:] = 0.0
                data[method + "_err"] = err
                data[method + "_var"] = a.variance
            for key, val in data.items():
                store.setdefault(key, []).append(val.copy())
    data = {key: np.concatenate(v) for key, v in store.items()}
    loss = {m: data[m + "_err"] ** 2 * 1e6 for m in methods}
    best = min(f.METHODS, key=lambda m: loss[m].mean())
    result = []
    for name, mse in loss.items():
        err = data[name + "_err"]
        var = data[name + "_var"]
        gap = loss[best] - mse
        row = dict(
            pair=pair,
            k=k,
            rate=rate,
            panel=panel,
            n=n,
            paths=reps,
            cap=cap,
            truth=truth,
            gate=data["gate"].mean(),
            shrinkage=data["shrinkage"].mean(),
            method=name,
            mse=mse.mean(),
            rmse_pp=np.sqrt(mse.mean()) / 10,
            delta=gap.mean(),
            paired_se=gap.std(ddof=1) / np.sqrt(reps),
            best=best,
            best_mse=loss[best].mean(),
            bias_pp=err.mean() * 100,
            sign_mismatch=(np.sign(err + truth) != np.sign(truth)).mean(),
            ties=(err + truth == 0.0).mean(),
        )
        if np.isfinite(var).all():
            lo, hi = f.calibrated(err + truth, var, n, census=cap >= ff.sum())
            row.update(
                coverage=((lo <= truth) & (truth <= hi)).mean(), width_pp=(hi - lo).mean() * 100
            )
        result.append(row)
    np.savez_compressed(DEST / f"{panel}_{pair}_k{k}_b{rate}.npz", **data)
    return result


def jobs():
    for rate in (10, 15, 20):
        yield 2, 10, rate, "main", 20000
    for i in [18, 21, 35]:
        for rate in [10, 20]:
            yield 2, 10, rate, "omit" + str(i), 4000
    for fold in range(4):
        yield 2, 10, 20, "fold" + str(fold), 2000
    for pair, k in [(1, 10), (1, 8), (1, 5), (2, 8), (2, 5)]:
        for rate in (20, 30):
            yield pair, k, rate, "main", 2000


def run():
    DEST.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        out = pd.DataFrame([row for batch in pool.map(evaluate, jobs()) for row in batch])
    out.to_csv(DEST / "metrics.csv", index=False)
    print(
        out.query("pair==2 and k==10 and method==@NAME")[
            [
                "panel",
                "rate",
                "mse",
                "best",
                "best_mse",
                "delta",
                "paired_se",
                "coverage",
                "shrinkage",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
