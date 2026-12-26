"""Post-hoc I1 mechanism checks. No new policy or access to a future answer in the design."""

import sys
import json
import numpy as np
import pandas as pd
from mix_independent_run import f, OUT, verify, sha, deny, variants

DEST = OUT.parent / "mix_pair_audit" / "aime"
N = 30
K = 10
R = 10000
FOCUS = 15  # zero-based released row index. Used for scoring, never ranking.


def design(fit, pv, v, cap):
    g = min(16, cap // (2 * K), N)
    cost = fit.cost.sum(2)
    w = np.sqrt(pv / cost)
    order, strata, size = f.order_for(w, pv, cost, v[:, :, 0], g)
    return w, order, strata, size


def play(y, order, strata, size, cap, pred):
    # Read the real tape using the frozen pay-before-read path. Score each draw twice
    # on an identical ledger, with the historical difference and with no centering.
    s, fail, paid, done, total = f._charge(y, cap, 2 * order, np.ones_like(order, dtype=bool))
    assert np.all(paid == cap)
    used = done[:, :, 0]
    obs = (s == K).astype(float) @ [-1.0, 1.0]
    weight = np.zeros_like(obs)
    counts = []
    for h, nh in enumerate(size):
        mask = used & (strata == h)
        mh = mask.sum(1)
        assert (mh >= 1).all()
        counts.append(mh)
        weight += mask * (nh / mh)[:, None]
    np.testing.assert_allclose(weight.sum(1), N)
    direct = (weight * obs).mean(1)
    corrected = pred.mean(1) + (weight * (obs - pred)).mean(1)
    return corrected, direct, s, fail, used, np.stack(counts, 1), weight


def certificate(strata, order, weight, pred, x, y, obs):
    # Full fixed tape is only used after charging. For each prefix and stratum count,
    # summing largest (smallest) costs gives the sharp max (min) over all permutations.
    g = int(strata.max() + 1)
    assert np.all(strata == strata[0]) and np.allclose(pred, pred[0], atol=1e-13, rtol=0)
    sequence = np.take_along_axis(strata, order, 1)
    assert np.all(sequence == sequence[0])
    first, _ = x.reference()
    wins, costs = y.reference()
    spent = costs.sum(1)
    pop = wins.astype(float) @ [-1.0, 1.0]
    h = strata[0]
    prefix = []
    byh = []
    for j in range(1, N + 1):
        num = np.bincount(sequence[0, :j], minlength=g)
        lo = hi = 0
        for b, num_b in enumerate(num):
            c = np.sort(spent[h == b])
            lo += c[:num_b].sum()
            hi += c[::-1][:num_b].sum()
        prefix.append(
            dict(
                slot=j,
                stratum=sequence[0, j - 1] + 1,
                min_cost=lo,
                max_cost=hi,
                **{f"n{k + 1}": v for k, v in enumerate(num)},
            )
        )
    upper = pd.DataFrame(prefix)
    upper.to_csv(DEST / "prefix_bounds.csv", index=False)
    assert upper.at[18, "max_cost"] == 118 and upper.at[22, "min_cost"] > 120
    for b in range(g):
        sel = h == b
        byh.append(
            dict(
                stratum=b + 1,
                ids=" ".join(map(str, np.where(sel)[0])),
                all_pass_arms=wins[sel].sum(),
                unequal=int((pop[sel] != 0).sum()),
                cost=spent[sel].sum(),
                guaranteed=upper.loc[upper.max_cost <= 120, f"n{b + 1}"].max(),
                possible=upper.loc[upper.min_cost <= 120, f"n{b + 1}"].max(),
                observed_min=int(obs[:, b].min()),
                observed_max=int(obs[:, b].max()),
                residual_span=float(np.ptp((pop - pred[0])[sel])),
            )
        )
    pd.DataFrame(byh).to_csv(DEST / "strata.csv", index=False)
    assert not wins[h >= 2].any()
    assert np.all(obs[:, :2] == 5) and np.all(obs[:, 2] == 3)
    assert all(q["residual_span"] < 1e-14 for q in byh[3:])
    r = (pop - pred[0])[h == 2]
    values, freq = np.unique(r, return_counts=True)
    assert sorted(freq) == [1, 4]
    gap = np.ptp(values)
    exact = (gap / N) ** 2 * (5 / 3 - 1) * 1e6
    # Equivalent finite-population formula only for this fixed 3-of-5 stratum.
    np.testing.assert_allclose(exact, (5 / N) ** 2 * (1 - 3 / 5) * r.var(ddof=1) / 3 * 1e6)
    frame = pd.DataFrame(
        dict(
            index=np.arange(N),
            stratum=h + 1,
            rank_weight=weight[0],
            w1_A=first[:, 0],
            w1_B=first[:, 1],
            w2_A=wins[:, 0],
            w2_B=wins[:, 1],
            w2_cost=spent,
            pred_B_minus_A=pred[0],
            w2_true=pop,
        )
    )
    frame.to_csv(DEST / "task_evidence.csv", index=False)
    return dict(
        guaranteed_prefix=int(upper.loc[upper.max_cost <= 120, "slot"].max()),
        slot19_upper=int(upper.at[18, "max_cost"]),
        slot23_lower=int(upper.at[22, "min_cost"]),
        delta=float(gap),
        theory_mse=exact,
        third_stratum_size=5,
        third_stratum_sample=3,
    )


def examine(rate):
    cap = f.limit(N, K, rate)
    path = OUT / "pools/aime26.npy"
    assert sha(path) == json.loads((OUT / "admission.json").read_text())["pools"]["aime26"]["hash"]
    real = np.load(path, allow_pickle=False)
    x, y = [f.Window(real[:, :, i : i + 10]) for i in (0, 10)]
    u, v = (f.uniforms("mix_i1_aime26_0", N, K, i, R) for i in (0, 10))
    a = f.stage(x, cap, u)["Mix"]
    hist = a.successes, a.failures
    fit, pv = f.posterior(*hist, K)
    pred = fit.mean @ [-1.0, 1.0]
    w, o, h, size = design(fit, pv, v, cap)
    primary = play(y, o, h, size, cap, pred)
    # Randomize task membership only. All W1 and W2 outcomes stay assigned
    # to the real task, both W1 and W2 charges remain those actually paid.
    rng = np.random.default_rng(f.seed_for(41013, "i1_order_association"))
    perm = rng.random((R, N)).argsort(1)
    new_order = np.take_along_axis(perm, o, 1)
    new_h = np.empty_like(h)
    np.put_along_axis(new_h, perm, h, axis=1)
    control = play(y, new_order, new_h, size, cap, pred)
    frozen = f.stage(y, cap, v, hist)
    name, forecast, rule = next(variants(*hist, K, cap))
    frozen[name] = f.priority(y, cap, v, forecast, *rule)
    # W2 references are used for diagnosis only from here on.
    wins, _ = y.reference()
    truth = (wins.astype(float) @ [-1.0, 1.0]).mean()
    rows = []

    def collect(method, est, s, fail, paired):
        done = (s == K) | (fail == 1)
        assert ((s + fail).sum((1, 2)) == cap).all()
        assert np.array_equal(s == K, done & wins)
        if paired is None:
            effective = done.copy()
        else:
            effective = np.where(
                np.broadcast_to(paired, (R, N))[:, :, None], done.all(2, keepdims=True), done
            )
        loss = (est - truth) ** 2 * 1e6
        missing = ~done[:, FOCUS, 0]
        critical = ~effective[:, FOCUS, 0]
        miss = ((~done) & wins).sum((1, 2))
        uncorr = ((~effective) & wins).sum((1, 2))
        row = dict(
            rate=rate,
            method=method,
            cap=cap,
            prior=a.paid.mean(),
            paths=R,
            mse=loss.mean(),
            rmse_pp=np.sqrt(loss.mean()) / 10,
            mse_se=loss.std(ddof=1) / np.sqrt(R),
            bias_pp=(est.mean() - truth) * 100,
            both_w1=(((a.successes == K) | (a.failures == 1)).all(2)).mean(),
            full_w1=(((a.successes == K) | (a.failures == 1)).all((1, 2))).mean(),
            complete_pairs=done.all(2).sum(1).mean(),
            miss_paths=(miss > 0).sum(),
            uncorrected_positive_paths=(uncorr > 0).sum(),
            focus_A_miss=missing.sum(),
            focus_A_uncorrected=critical.sum(),
            focus_loss_share=loss[critical].sum() / loss.sum() if loss.sum() > 0 else np.nan,
            loss_when_all_positives=loss[uncorr == 0].sum() / R,
            loss_if_missing=loss[uncorr > 0].sum() / R,
            reference=truth,
        )
        rows.append(row)

    with np.load(OUT / "draws" / f"aime26_0_{rate}.npz") as d:
        for method in ("SRS", "HistJoint", "PairCov", "ArmStrata", "PairStrata", "Mix-R"):
            r = frozen[method]
            np.testing.assert_allclose(r.estimate, d[method + "_est"], atol=1e-13, rtol=0)
            group = rule[0] if method == "Mix-R" else method != "ArmStrata"
            collect(method, r.estimate, r.successes, r.failures, group)
        paired = frozen["PairStrata"]
        np.testing.assert_array_equal(paired.successes, primary[2])
        np.testing.assert_array_equal(paired.failures, primary[3])
        np.testing.assert_allclose(paired.estimate, primary[0], atol=1e-13, rtol=0)
    for label, r in [("original", primary), ("random_membership", control)]:
        for center in [True, False]:
            if label == "original" and center:
                continue
            collect(
                label + ("_centered" if center else "_raw"), r[0 if center else 1], r[2], r[3], True
            )
    if rate == 20:
        proof = certificate(h, o, w, pred, x, y, primary[5])
        assert not rule[0].any()
        assert np.all(primary[1] == truth)
        assigned = primary[4][:, 26]
        err = primary[0] - truth
        # The actual 20% Mix design is entirely separate arms. Split each
        # path's squared error over its contributing terms (cross products shared).
        mix = frozen[name]
        pr = np.minimum(1, rule[1] * mix.threshold[:, None, None])
        incl = (mix.successes == K) | (mix.failures == 1)
        contrib = (wins - fit.mean) * [-1.0, 1.0] * (incl / pr - 1) / N
        np.testing.assert_allclose(contrib.sum((1, 2)), mix.estimate - truth, rtol=0, atol=1e-14)
        parts = (contrib * (mix.estimate - truth)[:, None, None]).mean(0) * 1e6
        np.testing.assert_allclose(parts.sum(), np.mean((mix.estimate - truth) ** 2) * 1e6)
        pd.DataFrame(
            dict(
                index=np.repeat(np.arange(N), 2),
                arm=np.tile(["A", "B"], N),
                mean=fit.mean[0].ravel(),
                w1_success=a.successes[0].ravel(),
                w1_failure=a.failures[0].ravel(),
                w2_true=wins.ravel(),
                included=incl.mean(0).ravel(),
                loss_part=parts.ravel(),
            )
        ).to_csv(DEST / "mix_units.csv", index=False)
        proof.update(
            mix_focus_loss_part=parts[FOCUS, 0],
            mix_focus_share=parts[FOCUS, 0] / parts.sum(),
            slot20_upper=int(pd.read_csv(DEST / "prefix_bounds.csv").iloc[19].max_cost),
            slot22_lower=int(pd.read_csv(DEST / "prefix_bounds.csv").iloc[21].min_cost),
            draws=R,
            observed_mse=(err**2).mean() * 1e6,
            single_included=int(assigned.sum()),
            mean_err_pp_in=100 * err[assigned].mean(),
            mean_err_pp_out=100 * err[~assigned].mean(),
            focus_A_miss_mix=int((frozen[name].successes[:, FOCUS, 0] != K).sum()),
        )
        (DEST / "certificate.json").write_text(json.dumps(proof, indent=2) + "\n")
    return rows


def main():
    verify()
    DEST.mkdir(parents=True, exist_ok=True)
    with f.threadpool_limits(limits=1):
        stats = pd.DataFrame([r for rate in (10, 15, 20) for r in examine(rate)])
    stats.to_csv(DEST / "comparisons.csv", index=False)
    print(
        stats.query("rate==20")[
            ["method", "mse", "miss_paths", "focus_A_uncorrected", "focus_loss_share"]
        ].to_string(index=False)
    )
    print((DEST / "certificate.json").read_text())


if __name__ == "__main__":
    sys.addaudithook(deny)
    main()
