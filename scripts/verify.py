"""Offline consistency checks for the released F1 tables. Python 3.9+."""

import csv
import hashlib
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(valid, message):
    if not valid:
        raise ValueError(message)


def close(actual, expected):
    check(math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-13),
          f"Mismatch {actual} vs {expected}")


def manifest():
    files = set()
    for row in read("sources.csv"):
        name = row["export"]
        if not name:
            continue
        checksum = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        check(checksum == row["export_sha256"], f"Hash mismatch {name}")
        check(len(read(name)) == int(row["rows"]), f"Size mismatch {name}")
        files.add(name)
    check(files == {p.relative_to(ROOT).as_posix() for p in ROOT.glob("*/*.csv")},
          "Unlisted or missing table")
    print(f"{len(files)} exported CSV files match sources.csv")


def audit_totals(g):
    main = read(f"{g}/mix_original.csv")
    tests = read(f"{g}/ablation.csv")
    extra = read(f"{g}/tight10.csv") if g == "002" else []
    check((len(main), len(tests)) == (1079, 108), "Missing settings")
    for r in main + tests + extra:
        close(r["mse"], float(r["rmse"]) ** 2)
        close(r["total_paid"], float(r["prior_paid"]) + float(r["new_paid"]))
        check(float(r["new_paid"]) <= int(r["cap"]), "New window overrun")
        prior_cap = int(r.get("history_cap", r.get("prior_cap")))
        check(float(r["prior_paid"]) <= prior_cap, "History overrun")
        check(int(r["paths"]) == 2000 and int(r.get("overspend", 0)) == 0, "Protocol")
    for r in read(f"{g}/coverage.csv"):
        if r["ci"]:
            close(float(r["covered_count"]) / int(r["paths"]), r["coverage"])
    panels = {}
    for r in main:
        if r["scenario"] == "carry" and r["window"] == "W2":
            key = (r["panel"], r["k"], r["rate"])
            panels.setdefault(key, {})[r["method"]] = r
    check(len(panels) == 19 and all(len(p) == 13 for p in panels.values()), "Replay grid")
    for r in tests:
        m = panels["main", r["k"], r["rate"]]["Mix"]
        close(float(m["mse"]) - float(r["mse"]), r["vs_mix"])
    for r in read(f"{g}/comparisons.csv"):
        close(float(r["control_mse"]) - float(r["mix_mse"]), r["delta"])
        check((float(r["low"]) > 0) == (r["wins"] == "True"), "Win rule")
    print(f"{g} passed 19 panels, 1079 summary rows and 108 ablations")


def audit_paths(g):
    estimates = read(f"{g}/estimates.csv")
    methods = set(estimates[0]) - {"rate", "path"}
    rates = {20, 30, 40} if g == "001" else {10, 20, 30, 40}
    check(len(methods) == 13 and len(estimates) == 2000 * len(rates), "Draw shape")
    for rate in sorted(rates):
        draws = [row for row in estimates if int(row["rate"]) == rate]
        check([int(row["path"]) for row in draws] == list(range(2000)), "Draw order")
        if rate == 10:
            table = read("002/tight10.csv")
            results = {r["method"]: r for r in table}
            contrasts = {m: r for m, r in results.items() if m != "Mix"}
        else:
            def match(row):
                return (int(row["rate"]) == rate and row["panel"] == "main"
                        and row["scenario"] == "carry" and row["window"] == "W2"
                        and int(row["k"]) == 10)

            results = {r["method"]: r for r in read(f"{g}/mix_original.csv") if match(r)}
            contrasts = {r["control"]: r for r in read(f"{g}/comparisons.csv")
                         if match(r) and r["contrast"] == "control_minus_mix"}
        check(set(results) == methods and set(contrasts) == methods - {"Mix"}, "Methods")
        truth = float(results["Mix"]["truth"])
        loss = {}
        for m, r in results.items():
            error = [float(row[m]) - truth for row in draws]
            loss[m] = [x * x for x in error]
            close(statistics.fmean(loss[m]), r["mse"])
            close(statistics.fmean(error), r["bias"])
            invalid = sum((float(row[m]) * truth <= 0) for row in draws)
            close(invalid / len(draws), r["sign_error"])
        for m, r in contrasts.items():
            delta = [a - b for a, b in zip(loss[m], loss["Mix"])]
            mean = statistics.fmean(delta)
            se = statistics.stdev(delta) / math.sqrt(len(delta))
            z = statistics.NormalDist().inv_cdf(1 - 0.025 / float(r["family"]))
            close(mean, r["delta"])
            close(se, r["se"])
            close(mean - z * se, r["low"])
            close(mean + z * se, r["high"])
        print(f"{g} k=10 W2 {rate}% verified 13 estimators and 12 paired contrasts")


if __name__ == "__main__":
    manifest()
    for group in ("001", "002"):
        audit_totals(group)
        audit_paths(group)
