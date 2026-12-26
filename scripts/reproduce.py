"""Check the archived results or replay the graded pools in a temporary directory."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
INDEPENDENT = Path("outputs/mix_independent_v1")
PAIR = Path("outputs/mix_pair_audit")


def check_files(base, index):
    for name, expected in index.items():
        path = base / name
        if not path.resolve().is_relative_to(base) or not path.is_file():
            raise ValueError(f"Invalid file: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed archive file: {name}")


def load_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def archive_checks():
    index = load_json("evidence.json")
    check_files(ROOT, index)
    check_files(ROOT, load_json("bundle.json"))
    check_files(ROOT, load_json(INDEPENDENT / "prescore.json")["files"])
    check_files(
        ROOT / INDEPENDENT / "frozen",
        load_json(INDEPENDENT / "algorithm.json")["hashes"],
    )
    pools = load_json(INDEPENDENT / "admission.json")["pools"]
    check_files(
        ROOT / INDEPENDENT / "pools", {k + ".npy": v["hash"] for k, v in pools.items()}
    )
    with (ROOT / "history/manifest.csv").open(encoding="utf-8", newline="") as f:
        history = list(csv.DictReader(f))
    check_files(ROOT / "history/tables", {r["table"]: r["sha256"] for r in history})
    count = 0
    for row in history:
        with (ROOT / "history/tables" / row["table"]).open(
            encoding="utf-8", newline=""
        ) as f:
            n = sum(1 for _ in csv.DictReader(f))
        if n != int(row["rows"]):
            raise ValueError(row["table"])
        count += n
    print(
        f"{len(index)} files checked. History: {len(history)} tables, {count} rows.",
        flush=True,
    )
    return index


def run(root, *args):
    env = dict(os.environ)
    env.update(
        PYTHONPATH=os.pathsep.join(str(root / d) for d in ("src", "scripts")),
        PYTHONDONTWRITEBYTECODE="1",
        MPLBACKEND="Agg",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    subprocess.run([sys.executable, "-B", *args], cwd=root, env=env, check=True)


def check_pair(root):
    import pandas as pd

    for path in (ROOT / PAIR).rglob("*.csv"):
        if path.name == "response_checks.csv":
            continue  # Requires the full released responses. This is checked by hash only.
        pd.testing.assert_frame_equal(
            pd.read_csv(path),
            pd.read_csv(root / path.relative_to(ROOT)),
            check_exact=False,
            atol=1e-9,
            rtol=1e-9,
        )
    cert = PAIR / "aime/certificate.json"
    rebuilt = json.loads((root / cert).read_text())
    for key, value in load_json(cert).items():
        actual = rebuilt[key]
        if not math.isclose(actual, value, rel_tol=1e-9, abs_tol=1e-10):
            raise ValueError(key)
    print("PairStrata mechanism, risk and AIME certificate verified.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("check", "f1", "cost", "i1", "all"), nargs="?", default="check"
    )
    parser.add_argument("--workers", type=int, default=4, help="I1 worker processes")
    opts = parser.parse_args()
    if not __debug__ or os.getenv("PYTHONOPTIMIZE") or opts.workers < 1:
        parser.error(
            "Use normal Python with assertions enabled and at least one worker."
        )
    index = archive_checks()
    run(ROOT, "f1/verify.py")
    if opts.mode == "check":
        run(ROOT, "-m", "pytest", "-q", "-p", "no:cacheprovider")
        run(ROOT, "compare.py")
        return
    with tempfile.TemporaryDirectory(prefix="mix-replay-") as folder:
        target = Path(folder)
        for name in index:
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target / name)
        if opts.mode in ("all", "f1"):
            run(target, "scripts/recheck_f1.py")
        if opts.mode in ("all", "cost"):
            run(target, "scripts/mix_cost_reproduce.py")
            if len(list((target / "outputs/mix_cost_v1/draws").glob("*.npz"))) != 42:
                raise ValueError("Expected all 42 Mix-R draw files")
        if opts.mode in ("all", "i1"):
            run(
                target,
                "scripts/mix_independent_run.py",
                "run",
                "--workers",
                str(opts.workers),
            )
            run(target, "scripts/mix_independent_verify.py")
            run(target, "compare.py")
        if opts.mode == "all":
            for name in ["aime_explain", "physics_explain", "mix_risk", "pair_figure"]:
                run(target, f"scripts/i1_{name}.py")
            check_pair(target)
    print(f"Replay complete: {opts.mode}", flush=True)


if __name__ == "__main__":
    main()
