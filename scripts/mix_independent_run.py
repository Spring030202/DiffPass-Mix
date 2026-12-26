"""I1: frozen Mix-R, unchanged thirteen controls and the one locked ablation."""

import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import argparse

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from mix_independent_fetch import OUT, CACHE, ROOT, sha
from mix_independent_questions import POOLS

FROZEN = OUT / "frozen"
EXPECTED = "b7ec918ed5cef194b4f22a20fdcb257f788ca50879b101b8dd22def4e54fda5a"
if sha(OUT / "algorithm.json") != EXPECTED:
    raise RuntimeError("Algorithm manifest changed")
for rel, digest in json.loads((OUT / "algorithm.json").read_text())["hashes"].items():
    if sha(FROZEN / rel) != digest:
        raise RuntimeError("Frozen file changed: " + rel)
sys.path[:0] = [str(FROZEN / "scripts"), str(FROZEN / "src")]
import f1_replay as f
from mix_cost_center import centered, NAME
from mix_rare import sparse, variants
from mix_cost_research import deny

for module in (
    "f1_replay",
    "mix_cost_center",
    "mix_rare",
    "rf_mix",
    "rf_joint",
    "diffpass.riskfirst",
):
    assert Path(sys.modules[module].__file__).resolve().is_relative_to(FROZEN)
assert f.multiplier() == 2.2898344990857575
BOTH = ("Mix-R", NAME)
METHODS = (*f.METHODS, *BOTH)
FAMILY = 260
LOCK = OUT / "prescore.json"
K = 10


def now():
    return datetime.now(timezone.utc).isoformat()


def verify():
    for rel, digest in json.loads(LOCK.read_text())["files"].items():
        if sha(ROOT / rel) != digest:
            raise RuntimeError("mismatch " + rel)


def freeze():
    files = [
        OUT / "PLAN.md",
        OUT / "algorithm.json",
        OUT / "sources.json",
        OUT / "overlap/audit.json",
        OUT / "overlap/matches.csv",
        OUT / "overlap/summary.csv",
        OUT / "overlap/inventory.csv",
        Path(__file__),
        Path(__file__).with_name("mix_independent_fetch.py"),
        Path(__file__).with_name("mix_independent_questions.py"),
        Path(__file__).with_name("mix_independent_overlap.py"),
    ]
    assert (
        sha(CACHE / "questions.jsonl")
        == json.loads((OUT / "overlap/audit.json").read_text())["new_sha256"]
    )
    obj = dict(
        locked_utc=now(),
        files={str(p.resolve().relative_to(ROOT)): sha(p) for p in files},
        methods=METHODS,
        family=FAMILY,
        jobs=list(jobs()),
    )
    with LOCK.open("x") as g:
        json.dump(obj, g, indent=2, sort_keys=True)
    LOCK.chmod(0o444)
    print("Locked", sha(LOCK), len(obj["jobs"]))


def extract(name):
    n, t = POOLS[name]
    bank = []
    report = []
    prompts = []
    for arm in "AB":
        p = CACHE / f"{name}_{arm}.parquet"
        job = next(
            r for r in json.loads((OUT / "sources.json").read_text()) if r["local"] == p.name
        )
        f.require(sha(p) == job["sha256"], "bad input")
        if name == "codecontests":
            tab = pq.read_table(p, columns=["orig_dset_idx", "question", "samples", "correct"])
            prompts.append(tab.select(["orig_dset_idx", "question"]).to_pylist())
            samples = tab["samples"].to_pylist()
            scores = tab["correct"].to_pylist()
            f.require(
                len(samples) == len(scores) == n and all(len(s) == t for s in samples + scores),
                "bad shape",
            )
            f.require(all(type(s) is bool for row in scores for s in row), "bad bool grade")
        else:
            tab = pq.read_table(p, columns=["extra_info.index", "prompt", "response", "score"])
            ids = tab["index"].to_numpy()
            prompts.append(tab.select(["index", "prompt"]).to_pylist())
            f.require(np.array_equal(ids, np.repeat(np.arange(n), t)), "unordered task ids")
            samples = np.asarray(tab["response"].to_pylist(), dtype=object).reshape(n, t).tolist()
            scores = tab["score"].to_numpy().reshape(n, t)
        y = np.asarray(scores)
        f.require(y.shape == (n, t) and np.isin(y, [0, 1]).all(), "nonbinary/missing label")
        f.require(all(isinstance(s, str) for row in samples for s in row), "missing response")
        blank = np.array([[not s.strip() for s in row] for row in samples])
        dup = sum(len(row) - len(set(row)) for row in samples)
        report.append(
            dict(
                pool=name,
                arm=arm,
                n=n,
                trials=t,
                rows=n * t,
                empty=int(blank.sum()),
                empty_pass=int(y[blank].sum()),
                exact_string_repeats=dup,
                unused=n * (t % 20),
                sha256=job["sha256"],
            )
        )
        bank.append(y.astype(np.int8))
    f.require(prompts[0] == prompts[1], "arm mismatch")
    return np.stack(bank, axis=1), report


def open_scores():
    verify()
    (OUT / "pools").mkdir(exist_ok=True)
    meta = {}
    info = []
    for name in POOLS:
        try:
            y, desc = extract(name)
        except (ValueError, TypeError) as err:
            meta[name] = {"excluded": str(err)}
            print(name, "excluded", str(err), flush=True)
            continue
        path = OUT / "pools" / f"{name}.npy"
        np.save(path, y, allow_pickle=False)
        info.extend(desc)
        meta[name] = {"hash": sha(path), "shape": list(y.shape)}
        print(name, y.shape, flush=True)
    pd.DataFrame(info).to_csv(OUT / "quality.csv", index=False)
    (OUT / "admission.json").write_text(
        json.dumps(dict(utc=now(), lock=sha(LOCK), pools=meta), indent=2)
    )


def jobs():
    for pos in range(0, 100, 20):
        for rate in [15, 20, 10, 30] if pos == 0 else [15, 20, 10]:
            for name, (_, t) in POOLS.items():
                if t >= pos + 20:
                    yield name, pos, rate, 10000 if pos == 0 and rate != 30 else 2000


def sample(x, y, cap, u, v):
    start = f.stage(x, cap, u)["Mix"]
    hist = start.successes, start.failures
    for a in hist:
        a.setflags(write=False)
    gate = sparse(hist[0], K)
    models = f.stage(y, cap, v, hist)
    name, fit, design = next(variants(*hist, K, cap))
    assert name == "Mix-R"
    shrink, fraction = centered(*hist, K, fit)
    for m, h in [(name, fit), (NAME, shrink)]:
        models[m] = f.priority(y, cap, v, h, *design)
        for field in ("successes", "failures", "estimate", "variance"):
            np.testing.assert_array_equal(
                getattr(models[m], field)[~gate], getattr(models["Mix"], field)[~gate]
            )
    for field in ("successes", "failures", "paid", "threshold"):
        np.testing.assert_array_equal(getattr(models[name], field), getattr(models[NAME], field))
    # Full outcomes are used exclusively below for verification and scoring.
    wins, ff = y.reference()
    first = x.reference()[1].sum()
    assert (start.paid == min(cap, first)).all()
    out = {
        "gate": gate,
        "prior": start.paid,
        "shrinkage": fraction,
        "w1_full": (hist[0] == K).sum((1, 2)),
    }
    for m, r in models.items():
        assert (r.paid == min(cap, ff.sum())).all()
        assert ((r.successes + r.failures) <= ff).all()
        assert np.isfinite(r.estimate).all()
        out[m + "_est"] = r.estimate
        out[m + "_miss"] = (wins & (r.successes != K)).sum((1, 2))
        out[m + "_paid"] = r.paid
        out[m + "_var"] = r.variance
    return out


def summarize(meta, raw, x, y):
    wins, ff = y.reference()
    truth = (wins.astype(float) @ [-1, 1]).mean()
    full = ff.sum()
    done = meta["cap"] >= full
    gate = raw["gate"]
    stats = dict(
        **meta,
        truth=truth,
        all_A=wins[:, 0].sum(),
        all_B=wins[:, 1].sum(),
        w1_full=x.reference()[1].sum(),
        w2_full=full,
        prior_reads=raw["prior"].mean(),
        gate_count=gate.sum(),
        gate_rate=gate.mean(),
        census=done,
    )
    rows = []
    losses = {}
    for m in METHODS:
        est = raw[m + "_est"].copy()
        if done:
            np.testing.assert_allclose(est, truth, rtol=0, atol=3e-15)
            est[:] = truth
        err = est - truth
        mse = losses[m] = err**2 * 1e6
        miss = raw[m + "_miss"]
        row = dict(
            **stats,
            method=m,
            reads=raw[m + "_paid"].mean(),
            mse=mse.mean(),
            se=mse.std(ddof=1) / np.sqrt(len(mse)),
            rmse_pp=np.sqrt(mse.mean()) / 10,
            bias_pp=err.mean() * 100,
            sign_mismatch=(np.sign(est) != np.sign(truth)).mean(),
            ties=(est == 0).mean(),
            missed=miss.mean(),
            miss_paths=(miss > 0).mean(),
            trigger_mse=mse[gate].mean() if gate.any() else np.nan,
            p99_abs_pp=np.quantile(abs(err), 0.99) * 100,
        )
        v = raw[m + "_var"]
        if np.isfinite(v).all():
            for typ, (lo, hi) in [
                ("wald", f.wald(est, v)),
                ("cal", f.calibrated(est, v, y.n, census=done)),
            ]:
                inc = (lo <= truth) & (truth <= hi)
                row[typ + "_cov"] = inc.mean()
                row[typ + "_width_pp"] = (hi - lo).mean() * 100
        rows.append(row)
    best = min(f.METHODS, key=lambda b: losses[b].mean())
    comps = []
    for m in BOTH:
        for c in f.METHODS:
            diff = f.contrast(losses[c], losses[m], FAMILY if meta["primary"] else 1)
            comps.append(dict(**meta, candidate=m, control=c, best=best, **diff))
    return rows, comps


def evaluate(job):
    name, pos, rate, count = job
    p = OUT / "pools" / f"{name}.npy"
    assert sha(p) == json.loads((OUT / "admission.json").read_text())["pools"][name]["hash"]
    a = np.load(p, allow_pickle=False)
    a.setflags(write=False)
    x, y = (f.Window(a[:, :, s : s + K]) for s in [pos, pos + K])
    stream = f"mix_i1_{name}_{pos}"
    cap = f.limit(x.n, K, rate)
    rngs = [np.random.default_rng(f.seed_for(55391, "riskfirst", stream, K, i)) for i in (0, K)]
    meta = dict(
        pool=name,
        offset=pos,
        rate=rate,
        paths=count,
        n=x.n,
        cap=cap,
        primary=pos == 0 and rate in (15, 20),
        independent=name != "imo-answerbench",
    )
    group = 500 if x.n >= 200 else 1000
    assert count % group == 0
    with f.threadpool_limits(limits=1):
        parts = []
        for _ in range(count // group):
            u, v = (rng.random((group, x.n, 2)) for rng in rngs)
            parts.append(sample(x, y, cap, u, v))
        raw = {key: np.concatenate([r[key] for r in parts]) for key in parts[0]}
        result = summarize(meta, raw, x, y)
    path = OUT / "draws" / f"{name}_{pos}_{rate}.npz"
    np.savez_compressed(path, **raw)
    print("complete", path.stem, count, flush=True)
    return result


def run(workers):
    verify()
    admission = json.loads((OUT / "admission.json").read_text())
    assert admission["lock"] == sha(LOCK)
    queue = [job for job in jobs() if "hash" in admission["pools"][job[0]]]
    assert list(map(list, jobs())) == json.loads(LOCK.read_text())["jobs"]
    (OUT / "draws").mkdir(exist_ok=True)
    data = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        todo = {pool.submit(evaluate, j): j for j in queue}
        for task in as_completed(todo):
            data[todo[task]] = task.result()
    for i, filename in enumerate(["metrics", "comparisons"]):
        rows = pd.DataFrame([row for j in queue for row in data[j][i]])
        rows.to_csv(OUT / (filename + ".csv"), index=False)
    verify()


if __name__ == "__main__":
    sys.addaudithook(deny)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["lock", "open", "run"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "lock":
        freeze()
    elif args.action == "open":
        open_scores()
    else:
        run(args.workers)
