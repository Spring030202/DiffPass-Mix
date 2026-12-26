"""Exploratory cost study using only released, completed F1 prefixes."""

import csv
import io
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pandas as pd
import f1_replay as f

OUT = f.ROOT / "outputs/mix_cost_v1"
DIGEST = {
    1: "05962d24559844f19e5ac2eabc9df9800ed1288c3e6e25ce120b334b2c89998c",
    2: "4c09085cb72cb85a21956ce5304debd423d8793e7c92d499a0344a2773edf615",
}


def deny(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.bind"}:
        raise RuntimeError("network disabled during offline research")


def load(pair, k=10, mask=None):
    f.require(pair in DIGEST and k in (5, 8, 10), "unregistered pool or prefix length")
    payload = (f.ROOT / "data" / f"prefixes_{pair}.csv").read_bytes()
    f.require(sha256(payload).hexdigest() == DIGEST[pair], "unverified prefixes")
    g = np.full((64, 2, 20), -1, dtype=np.int8)
    for row in csv.DictReader(io.StringIO(payload.decode())):
        key = (int(row["task_index"]), "AB".index(row["arm"]), int(row["trial"]))
        f.require(g[key] == -1, "duplicate")
        g[key] = int(row["passed"])
    if mask is not None:
        g = g[mask]
    return tuple(f.Window(g[:, :, start : start + k]) for start in (0, 10))


def designs(s, fail, k, cap):
    fit, pv = f.posterior(s, fail, k)
    avg = fit.cost.mean((1, 2), keepdims=True)
    flat = replace(fit, cost=np.broadcast_to(avg, fit.cost.shape))
    group, w, wp = f.decide(flat, pv, cap)
    ratio = fit.cost / avg
    for power in (0, 0.25, 0.5):
        design = group, w * ratio**power, wp * ratio.mean(2) ** power
        yield f"P{power}", fit, design
        yield f"P{power}_zero", replace(fit, mean=np.zeros_like(fit.mean)), design
    yield "orig_zero", replace(fit, mean=np.zeros_like(fit.mean)), f.decide(fit, pv, cap)


def screen(pair, rate, k=10):
    x, y = load(pair, k)
    u, v = (f.uniforms(f.STREAM, x.n, k, i, 2000) for i in (0, 10))
    cap = f.limit(x.n, k, rate)
    a = f.stage(x, cap, u)["Mix"]
    hist = a.successes, a.failures
    base = f.stage(y, cap, v, hist)
    pred = {
        name: f.priority(y, cap, v, fit, *design) for name, fit, design in designs(*hist, k, cap)
    }
    np.testing.assert_allclose(base["FlatCost"].estimate, pred["P0"].estimate, atol=1e-13)
    win, _ = y.reference()
    truth = (win.astype(float) @ [-1, 1]).mean()
    for name, result in (base | pred).items():
        miss = (win & (result.successes != k)).sum((1, 2))
        loss = (result.estimate - truth) ** 2 * 1e6
        yield dict(
            pair=pair,
            k=k,
            rate=rate,
            method=name,
            mse=loss.mean(),
            miss_paths=(miss > 0).sum(),
            miss_arms=miss.sum(),
            hit_part=loss[miss == 0].sum() / len(loss),
            miss_part=loss[miss > 0].sum() / len(loss),
        )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with f.threadpool_limits(limits=1):
        df = pd.DataFrame(
            r for pair in [2, 1] for rate in [20, 10, 30, 40] for r in screen(pair, rate)
        )
    df.to_csv(OUT / "screen.csv", index=False)
    print(df.pivot(index="method", columns=["pair", "rate"], values="mse").round(3).to_string())
