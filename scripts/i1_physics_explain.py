"""Post-score replay diagnostics on the actual I1 physics archive.

No new rule or estimated benchmark. Compare with the locked draws before
attributing errors. Complete reference outcomes are score-only.
"""

from concurrent.futures import ProcessPoolExecutor
import sys
import json
import numpy as np
import pandas as pd
from mix_independent_run import deny, f, verify, sha, ROOT, OUT, K, variants, sparse

NAME = "olympiad_physics"
DEST = ROOT / "outputs/mix_pair_audit/physics"
NAMES = ["Mix-R", "ArmJoint", "PairCov", "PairStrata"]
CLASSES = ["neither", "B_only", "A_only", "both"]


def diagnose(x, y, cap, u, v, archive, idx):
    r, n, _ = u.shape
    opening = f.stage(x, cap, u)["Mix"]
    hist = opening.successes, opening.failures
    for a in hist:
        a.setflags(write=False)
    name, fit, (group, w, wp) = next(variants(*hist, K, cap))
    assert name == "Mix-R" and not sparse(hist[0], K).any()
    _, pv = f.posterior(*hist, K)
    c = fit.cost.sum(2)
    ng = min(16, cap // (2 * K), n)
    _, strata, size = f.order_for(np.sqrt(pv / c), pv, c, v[:, :, 0], ng)
    allpair = np.ones((r, n), bool)
    masks = {"Mix-R": group, "PairCov": allpair, "ArmJoint": ~allpair}
    results = {m: f.priority(y, cap, v, fit, g, w, wp) for m, g in masks.items()}
    results["PairStrata"] = f._stratified(y, cap, v, fit, pv, True)
    masks["PairStrata"] = allpair
    # Score only after all paid results are fixed.
    won, ff = y.reference()
    truth = (won.astype(int) @ [-1, 1]).mean()
    cats = won.astype(int) @ [2, 1]
    residual = (won - fit.mean) * [-1.0, 1.0]
    label = strata + np.arange(r)[:, None] * ng

    def bystratum(q):
        return np.bincount(label.ravel(), weights=q.ravel(), minlength=r * ng).reshape(r, ng)

    layer_res = bystratum(residual.sum(2)) / size
    unseen = (hist[0] + hist[1]).sum(-1) == 0
    report = []
    for m, res in results.items():
        np.testing.assert_array_equal(res.estimate, archive[m + "_est"][idx])
        np.testing.assert_array_equal(res.paid, archive[m + "_paid"][idx])
        np.testing.assert_array_equal(
            (won & (res.successes != K)).sum((1, 2)), archive[m + "_miss"][idx]
        )
        assert (res.paid == min(cap, ff.sum())).all()
        paired = masks[m]
        finished = (res.successes == K) | (res.failures == 1)
        used = np.where(paired[..., None], finished.all(2, keepdims=True), finished)
        if m == "PairStrata":
            count = bystratum(used[:, :, 0])
            assert (count > 0).all()
            expansion = (size / count)[np.arange(r)[:, None], strata]
            factor = used * expansion[..., None]
        else:
            weight = np.where(paired[..., None], wp[..., None], w)
            prob = np.minimum(1.0, weight * res.threshold[:, None, None])
            factor = used / prob
        err = (res.estimate - truth) * 1000.0
        item = ((factor - 1) * residual).sum(2) * 1000.0 / n
        np.testing.assert_allclose(item.sum(1), err, atol=1e-11, rtol=0)
        out = dict(
            method=m,
            draw=np.arange(idx.start, idx.stop),
            err=err,
            loss=err**2,
            paired=paired.mean(1),
            unseen=unseen.mean(1),
            unseen_part=(item * unseen).sum(1) * err,
            observed_part=(item * (~unseen)).sum(1) * err,
            one_complete=(used.sum(2) == 1).sum(1),
            jointly_complete=used.all(2).sum(1),
        )
        if paired.all():
            deviation = bystratum(factor[:, :, 0]) - size
            center = (deviation * layer_res).sum(1) * 1000.0 / n
            out.update(
                layer_abs_imbalance=abs(deviation).sum(1),
                layer_mean_part=center * err,
                layer_within_part=(err - center) * err,
            )
        for j, cat in enumerate(CLASSES):
            sub = cats == j
            ec = item[:, sub].sum(1)
            out[cat + "_n"] = sub.sum()
            out[cat + "_part"] = ec * err
            out[cat + "_own"] = ec**2
            out[cat + "_paired"] = paired[:, sub].mean(1)
            out[cat + "_single"] = (used[:, sub].sum(2) == 1).sum(1)
            out[cat + "_full"] = used[:, sub].all(2).sum(1)
        report.append(pd.DataFrame(out))
    return pd.concat(report, ignore_index=True)


def cell(job):
    pos, rate = job
    p = OUT / "pools" / f"{NAME}.npy"
    assert sha(p) == json.loads((OUT / "admission.json").read_text())["pools"][NAME]["hash"]
    a = np.load(p, allow_pickle=False)
    a.setflags(write=False)
    x, y = (f.Window(a[:, :, s : s + K]) for s in [pos, pos + K])
    stream = f"mix_i1_{NAME}_{pos}"
    cap = f.limit(x.n, K, rate)
    rngs = [np.random.default_rng(f.seed_for(55391, "riskfirst", stream, K, i)) for i in (0, K)]
    archive = dict(np.load(OUT / "draws" / f"{NAME}_{pos}_{rate}.npz", allow_pickle=False))
    count = len(archive["gate"])
    assert count % 500 == 0
    with f.threadpool_limits(limits=1):
        batches = []
        for start in range(0, count, 500):
            u, v = (rng.random((500, x.n, 2)) for rng in rngs)
            batches.append(diagnose(x, y, cap, u, v, archive, slice(start, start + 500)))
    out = pd.concat(batches, ignore_index=True)
    out.insert(0, "offset", pos)
    out.insert(1, "rate", rate)
    print("Verified", pos, rate, count, flush=True)
    return out


def main():
    verify()
    DEST.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as executor:
        data = pd.concat(
            list(executor.map(cell, [(p, r) for p in [0, 20, 40] for r in [15, 20]])),
            ignore_index=True,
        )
    verify()
    group = data.groupby(["offset", "rate", "method"])
    table = group.mean(numeric_only=True).drop(columns=["draw"])
    table["paths"] = group.size()
    table["variance"] = group.err.var(ddof=0)
    table["bias_sq"] = table.err**2
    np.testing.assert_allclose(table.loss, table.variance + table.bias_sq, rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        table.loss, sum(table[c + "_part"] for c in CLASSES), rtol=0, atol=1e-9
    )
    paired = data.pivot(index=["offset", "rate", "draw"], columns="method", values="loss")
    contrasts = []
    for a, b in [
        ("Mix-R", "PairStrata"),
        ("Mix-R", "PairCov"),
        ("PairCov", "PairStrata"),
        ("ArmJoint", "PairCov"),
    ]:
        difference = (paired[a] - paired[b]).groupby(level=["offset", "rate"])
        contrasts.append(
            pd.DataFrame(
                dict(left=a, right=b, delta=difference.mean(), paired_se=difference.sem())
            ).reset_index()
        )
    table.to_csv(DEST / "decomposition.csv")
    pd.concat(contrasts).to_csv(DEST / "contrasts.csv", index=False)
    data.to_csv(DEST / "paths.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(
        table.loc[
            0,
            [
                "loss",
                "variance",
                "bias_sq",
                "both_part",
                "A_only_part",
                "B_only_part",
                "neither_part",
                "unseen_part",
                "paired",
            ],
        ]
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    sys.addaudithook(deny)
    main()
