"""Post-screen validation of Mix-R on the fixed archives."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import pandas as pd
import f1_replay as f
from mix_cost_research import load, OUT
from mix_rare import variants, sparse

STREAM = "mix_r_check_v1"
FAMILY = 2 * 20 * len(f.METHODS)
CANDIDATES = ("Mix-R", "Mix-R0")
BLOCK = 2000


def groups():
    local = f.ROOT / "data" / "groups.csv"
    if local.exists():
        return pd.read_csv(local)
    info = []
    for i in [1, 2]:
        source = f.ROOT / "outputs/f1_mix" / f"f1_00{i}"
        tasks = pd.read_csv(source / "tasks.csv").query("split=='eval'").reset_index(drop=True)
        folds = pd.read_csv(source / "optimization_folds.csv")
        f.require(tasks.task_id.equals(folds.task_id), "order mismatch")
        info.append(pd.DataFrame(dict(number=tasks.number, fold=folds.held_out_fold)))
    f.require(info[0].equals(info[1]), "mismatched folds")
    return info[0]


def draws(x, y, rate, path_count, stream):
    k, n = x.k, x.n
    cap = f.limit(n, k, rate)
    streams = [np.random.default_rng(f.seed_for(55391, "riskfirst", stream, k, i)) for i in (0, 10)]
    f.require(path_count % BLOCK == 0, "block length")
    store = {}
    for _ in range(path_count // BLOCK):
        u, v = (g.random((BLOCK, n, 2)) for g in streams)
        a = f.stage(x, cap, u)["Mix"]
        ledger = a.successes, a.failures
        base = f.stage(y, cap, v, ledger)
        gate = sparse(a.successes, k)
        models = dict()
        for name, fit, design in variants(*ledger, k, cap):
            r = f.priority(y, cap, v, fit, *design)
            models[name] = r
            if name in CANDIDATES:
                for col in ("estimate", "successes", "failures", "variance"):
                    np.testing.assert_array_equal(
                        getattr(r, col)[~gate], getattr(base["Mix"], col)[~gate]
                    )
        for col in ("successes", "failures", "paid", "threshold"):
            np.testing.assert_array_equal(
                getattr(models["Mix-R"], col), getattr(models["Mix-R0"], col)
            )
        # Scoring only; never supply truth or suffix lengths to a policy.
        won, ff = y.reference()
        first = x.reference()[1].sum()
        f.require((a.paid == min(first, cap)).all(), "opening cost")
        data = dict(gate=gate, prior=a.paid)
        for method, b in (base | models).items():
            f.require((b.paid == min(ff.sum(), cap)).all(), "current cost")
            f.require(np.isfinite(b.estimate).all(), "invalid result")
            if ff.sum() <= cap:
                np.testing.assert_allclose(
                    b.estimate, (won.astype(float) @ [-1, 1]).mean(), rtol=0, atol=2e-15
                )
            missed = (won & (b.successes != k)).sum((1, 2))
            for c, t in [
                ("est", b.estimate),
                ("var", b.variance),
                ("miss", missed.astype(np.int16)),
                ("paid", b.paid),
            ]:
                data[method + "_" + c] = t
        for key, val in data.items():
            store.setdefault(key, []).append(val.copy())
    return {key: np.concatenate(v) for key, v in store.items()}


def stats(arr, y, meta):
    won, ff = y.reference()
    n = y.n
    truth = (won.astype(float) @ [-1, 1]).mean()
    census = meta["cap"] >= ff.sum()
    scores = []
    losses = {}
    for m in (*f.METHODS, *CANDIDATES, "Tilt"):
        err = arr[m + "_est"] - truth
        if census:
            err[:] = 0.0
        v = arr[m + "_var"]
        miss = arr[m + "_miss"]
        loss = losses[m] = err**2 * 1e6
        row = dict(
            **meta,
            method=m,
            truth=truth,
            full=int(ff.sum()),
            wins_A=won[:, 0].sum(),
            wins_B=won[:, 1].sum(),
            gate=arr["gate"].mean(),
            prior_paid=arr["prior"].mean(),
            paid=arr[m + "_paid"].mean(),
            mse=loss.mean(),
            se=loss.std(ddof=1) / np.sqrt(len(loss)),
            bias_pp=err.mean() * 100,
            rmse_pp=np.sqrt(loss.mean()) / 10,
            p99_abs_pp=np.quantile(abs(err), 0.99) * 100,
            max_abs_pp=np.max(abs(err)) * 100,
            miss_paths=(miss > 0).sum(),
            miss_arms=miss.sum(),
            miss_mean=miss.mean(),
            miss_part=loss[miss > 0].sum() / len(loss),
            wrong_sign=(np.sign(err + truth) != np.sign(truth)).mean(),
        )
        if np.isfinite(v).all():
            for name, (lo, hi) in [
                ("wald", f.wald(err + truth, v)),
                ("cal", f.calibrated(err + truth, v, n, census=census)),
            ]:
                covered = (lo <= truth) & (truth <= hi)
                row[name + "_coverage"] = covered.mean()
                row[name + "_width_pp"] = np.mean(hi - lo) * 100
        scores.append(row)
    best = min(f.METHODS, key=lambda m: losses[m].mean())
    pairs = []
    for name in CANDIDATES:
        for control in f.METHODS:
            stat = f.contrast(losses[control], losses[name], FAMILY)
            pairs.append(
                dict(
                    **meta,
                    candidate=name,
                    control=control,
                    at_min=losses[control].mean() == losses[best].mean(),
                    **stat,
                )
            )
    return scores, pairs


def experiment(job):
    pair, k, rate, panel, count = job
    ids = groups()
    mask = None
    stream = STREAM
    if panel != "main":
        stream += "_" + panel
        mask = (ids.number != 73 if panel == "drop73" else ids.fold == int(panel[-1])).to_numpy()
    x, y = load(pair, k, mask)
    meta = dict(
        panel=panel, pair=pair, k=k, rate=rate, n=x.n, cap=f.limit(x.n, k, rate), paths=count
    )
    with f.threadpool_limits(limits=1):
        arr = draws(x, y, rate, count, stream)
        result = stats(arr, y, meta)
    file = OUT / "draws" / f"{panel}_{pair}_k{k}_b{rate}.npz"
    np.savez_compressed(file, **arr)
    print(file.stem, count, flush=True)
    return result


def jobs():
    for pair in [2, 1]:
        for k in (10, 8, 5):
            for rate in (20, 10, 30, 40) if k == 10 else (20, 30, 40):
                count = 50000 if pair == 2 and k == 10 and rate in [20, 10] else BLOCK
                yield pair, k, rate, "main", count
        for rate in [20, 30]:
            for fold in range(4):
                yield pair, 10, rate, "fold" + str(fold), BLOCK
        for rate in [10, 20, 30]:
            yield pair, 10, rate, "drop73", BLOCK


def run(workers):
    (OUT / "draws").mkdir(exist_ok=True, parents=True)
    groups().to_csv(OUT / "groups.csv", index=False)
    with ProcessPoolExecutor(max_workers=workers) as exe:
        scores, pairs = zip(*exe.map(experiment, jobs()), strict=True)
    for name, rows in [("metrics", scores), ("contrasts", pairs)]:
        df = pd.DataFrame([r for block in rows for r in block])
        df.to_csv(OUT / (name + ".csv"), index=False)
    print(
        df.query('panel=="main" and at_min and k==10 and rate<30')[
            ["pair", "rate", "candidate", "control", "mix_mse", "control_mse", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args().workers)
