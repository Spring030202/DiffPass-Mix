"""Real-archive regression tests for the rare-event Mix study."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import f1_replay as f  # noqa: E402
from mix_cost_research import load, OUT  # noqa: E402
from mix_cost_validate import jobs, groups, FAMILY  # noqa: E402
from mix_rare import variants, sparse  # noqa: E402
from mix_cost_center import centered  # noqa: E402
from mix_cost_integral import posthoc  # noqa: E402


@pytest.mark.parametrize(
    "pair,reads,counts", [(1, [809, 837], [[56, 0], [57, 2]]), (2, [295, 308], [[0, 1], [3, 0]])]
)
def test_real_prefixes(pair, reads, counts):
    x, y = load(pair)
    assert (x.grades >= 0).sum() + (y.grades >= 0).sum() == sum(reads)
    for i, t in enumerate([x, y]):
        won, ff = t.reference()
        np.testing.assert_array_equal(won.sum(0), counts[i])
        np.testing.assert_array_equal(t.grades >= 0, np.arange(t.k) < ff[..., None])
        assert ff.sum() == reads[i]
    if pair == 2:
        assert groups().number[y.reference()[0].any(1)].tolist() == [18, 21, 35]


@pytest.mark.parametrize(
    "pair,k,rate", [(1, 10, 20), (2, 10, 10), (2, 10, 20), (2, 10, 30), (2, 8, 20)]
)
def test_paid_only(pair, k, rate):
    x, y = load(pair, k)
    cap = f.limit(x.n, k, rate)
    u, v = (f.uniforms("mix_tests_v1", x.n, k, i, 128) for i in [0, 10])
    a = f.stage(x, cap, u)["Mix"]
    h = a.successes, a.failures
    for t in h:
        t.setflags(write=False)
    gate = sparse(h[0], k)
    if k == 10:
        assert gate.all() if pair == 2 else not gate.any()
    else:
        assert 0 < gate.sum() < len(gate)
    b = f.stage(y, cap, v, h)["Mix"]
    models = {}
    for name, fit, design in variants(*h, k, cap):
        r = f.priority(y, cap, v, fit, *design)
        models[name] = r
        if name == "Mix-R":
            modified, scale = centered(*h, k, fit)
            z = f.priority(y, cap, v, modified, *design)
            primary = (fit, design)
        if name != "Tilt":
            for prop in ("estimate", "successes", "failures", "variance"):
                np.testing.assert_array_equal(getattr(r, prop)[~gate], getattr(b, prop)[~gate])
    r = models["Mix-R"]
    for prop in ("successes", "failures", "threshold", "paid"):
        np.testing.assert_array_equal(getattr(r, prop), getattr(models["Mix-R0"], prop))
        np.testing.assert_array_equal(getattr(r, prop), getattr(z, prop))
    np.testing.assert_array_equal(r.estimate[gate], models["Tilt"].estimate[gate])
    np.testing.assert_allclose(
        z.estimate, (1 - scale) * r.estimate + scale * models["Mix-R0"].estimate, atol=2e-15, rtol=0
    )
    won, ff = y.reference()
    assert (r.paid == min(cap, ff.sum())).all()
    assert ((r.successes + r.failures) <= ff).all()
    risk = posthoc(won, ff, cap, v, *primary, r)
    assert (risk["integrated"] >= 0).all()
    if cap >= ff.sum():
        assert np.all(risk["integrated"] == 0)
    with pytest.raises(ValueError):
        next(variants(*h, k, int(a.paid.max()) - 1))


@pytest.mark.skipif(
    not (OUT / "draws").is_dir(),
    reason="Per-path verification needs generated draws. Run python reproduce.py cost.",
)
def test_report_consistency():
    df = pd.read_csv(OUT / "metrics.csv")
    comparisons = pd.read_csv(OUT / "contrasts.csv")
    assert len(df) == 16 * len(list(jobs()))
    assert len(comparisons.query('panel=="main"')) == FAMILY
    for (_, pair, k, rate), rows in df.groupby(["panel", "pair", "k", "rate"]):
        row = rows.iloc[0]
        assert len(rows) == 16 and rows.method.is_unique
        path = OUT / "draws" / f"{row.panel}_{pair}_k{k}_b{rate}.npz"
        with np.load(path, allow_pickle=False) as data:
            for r in rows.itertuples():
                estimates = data[r.method + "_est"]
                assert len(estimates) == r.paths
                assert (data[r.method + "_paid"] <= r.cap).all()
                assert (data["prior"] <= r.cap).all()
                np.testing.assert_allclose(
                    ((estimates - r.truth) ** 2).mean() * 1e6, r.mse, rtol=1e-10, atol=1e-11
                )
                assert data[r.method + "_miss"].sum() == r.miss_arms
