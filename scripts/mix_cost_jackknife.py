"""Exploratory sensitivity only: leave out each of the W2 all-pass tasks."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import f1_replay as f
from mix_cost_validate import groups, draws, stats
from mix_cost_research import load, OUT


def cell(job):
    number, rate = job
    ids = groups()
    mask = (ids.number != number).to_numpy()
    x, y = load(2, 10, mask)
    paths = 10000
    with f.threadpool_limits(limits=1):
        data = draws(x, y, rate, paths, "mix_r_delete_success_v1")
    meta = dict(
        panel="omit" + str(number),
        pair=2,
        k=10,
        rate=rate,
        n=x.n,
        cap=f.limit(x.n, 10, rate),
        paths=paths,
    )
    metrics, _ = stats(data, y, meta)
    target = "Mix-R"
    best = min((r for r in metrics if r["method"] in f.METHODS), key=lambda a: a["mse"])
    truth = best["truth"]
    for row in metrics:
        delta = (
            (data[best["method"] + "_est"] - truth) ** 2
            - (data[row["method"] + "_est"] - truth) ** 2
        ) * 1e6
        row.update(
            best=best["method"], delta=delta.mean(), paired_se=delta.std(ddof=1) / np.sqrt(paths)
        )
        if row["method"] == target:
            print(
                number,
                rate,
                best["method"],
                best["mse"],
                row["mse"],
                row["delta"],
                row["paired_se"],
                flush=True,
            )
    return metrics


def run():
    # Selection of omission sets deliberately uses target labels for diagnosis.
    # No W2 information reaches the estimator on the remaining 63 tasks.
    _, y = load(2)
    numbers = groups().number[y.reference()[0].any(1)].tolist()
    f.require(numbers == [18, 21, 35], "unexpected all-pass tasks")
    with ProcessPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(cell, [(i, r) for i in numbers for r in (10, 20)]))
    pd.DataFrame([a for cell_rows in result for a in cell_rows]).to_csv(
        OUT / "omit_success.csv", index=False
    )


if __name__ == "__main__":
    run()
