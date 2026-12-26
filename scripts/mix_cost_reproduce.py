"""Rebuild the Mix cost study in the extracted archive, comparing every table."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/mix_cost_v1"


def main():
    index = ROOT / "bundle.json"
    if not index.is_file():
        raise SystemExit("Run this verifier in an extracted Mix-R archive.")
    for name, digest in json.loads(index.read_text()).items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Input changed: " + name)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(str(ROOT / i) for i in ["src", "scripts"]),
        "PYTHONDONTWRITEBYTECODE": "1",
        "MPLBACKEND": "Agg",
        "OPENBLAS_NUM_THREADS": "1",
    }
    for module in (
        "research",
        "attribution",
        "validate",
        "integral",
        "jackknife",
        "center",
        "external",
        "figure",
    ):
        print("Replaying", module, flush=True)
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / f"mix_cost_{module}.py")],
            env=env,
            cwd=ROOT,
            check=True,
        )
    tables = sorted((ROOT / "expected").rglob("*.csv"))
    for target in tables:
        out = OUT / target.relative_to(ROOT / "expected")
        pd.testing.assert_frame_equal(
            pd.read_csv(target),
            pd.read_csv(out),
            check_dtype=False,
            atol=1e-10,
            rtol=1e-9,
            check_exact=False,
        )
    print("Verified", len(tables), "tables", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_mix_rare.py"],
        env=env,
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
