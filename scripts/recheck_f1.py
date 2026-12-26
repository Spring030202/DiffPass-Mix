"""Replay F1 from the two anonymized tapes. Check every archived MSE and main estimate."""

import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import f1_optimization as opt
import f1_replay as f
from mix_cost_research import load, deny


def compare(rows, path, keys):
    actual = pd.DataFrame(rows).set_index(keys).sort_index()
    target = (
        pd.read_csv(path, float_precision="round_trip").set_index(keys).sort_index()
    )
    assert actual.index.is_unique and target.index.is_unique
    pd.testing.assert_index_equal(actual.index, target.index)
    for key in ("mse", "bias", "rmse", "prior_paid", "new_paid", "total_paid", "cap"):
        np.testing.assert_allclose(actual[key], target[key], atol=1e-12, rtol=1e-10)
    print(path.name, "verified", len(actual))


def recheck(pair):
    folder = f.ROOT / "f1" / f"{pair:03d}"
    estimates = pd.read_csv(folder / "estimates.csv", float_precision="round_trip")
    keep = pd.read_csv(f.ROOT / "data/groups.csv").number.to_numpy() != 73
    assert keep.sum() == 63
    main, ablations = [], []
    for panel, k, rate in f.setup_list():
        x, y = load(pair, k, keep if panel == "drop73" else None)
        if panel == "reverse":
            x, y = (f.Window(w.grades[:, ::-1, :]) for w in (x, y))
        tables, raw = f.evaluate(x, y, panel, rate)
        main.extend(tables["mix_original"])
        if panel == "main":
            rows, _ = opt.evaluate(x, y, rate)
            ablations.extend(rows.values())
            if k == 10:
                wanted = estimates[estimates.rate == rate].sort_values("path")
                for m in f.METHODS:
                    np.testing.assert_allclose(
                        raw["carry_W2_" + m][:, 0], wanted[m], atol=1e-12, rtol=0
                    )
    if pair == 2:
        x, y = load(pair)
        cap = f.limit(64, 10, 10)
        u, v = [f.uniforms(f.STREAM, 64, 10, i, f.R) for i in (0, 10)]
        start = f.stage(x, cap, u)["Mix"]
        actions = f.stage(y, cap, v, (start.successes, start.failures))
        wanted = estimates[estimates.rate == 10].sort_values("path")
        for method, result in actions.items():
            np.testing.assert_allclose(
                result.estimate, wanted[method], atol=1e-12, rtol=0
            )
    compare(
        main,
        folder / "mix_original.csv",
        ["panel", "k", "base_rate", "rate", "scenario", "window", "method"],
    )
    compare(ablations, folder / "ablation.csv", ["k", "rate", "method"])
    print("F1", pair, "estimates verified", len(estimates) * len(f.METHODS), flush=True)


if __name__ == "__main__":
    sys.addaudithook(deny)
    with threadpool_limits(1):
        recheck(1)
        recheck(2)
