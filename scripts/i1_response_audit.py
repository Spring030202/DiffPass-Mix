"""Verify released trial alignment and duplicates without exporting responses."""

import sys
import json
import unicodedata
import numpy as np
import pyarrow.parquet as pq
import pandas as pd
from mix_independent_run import verify, OUT, CACHE, sha, deny


def normalize(s):
    return "".join(unicodedata.normalize("NFKC", s).casefold().split())


def audit(name):
    manifest = json.loads((OUT / "sources.json").read_text())
    data = np.load(OUT / "pools" / f"{name}.npy", allow_pickle=False)
    n, _, t = data.shape
    messages = []
    prompts = []
    for i, arm in enumerate("AB"):
        spec = next(m for m in manifest if m["pool"] == name and m["arm"] == arm)
        path = CACHE / spec["local"]
        assert sha(path) == spec["sha256"]
        a = pq.read_table(path, columns=["prompt", "extra_info.index", "score", "response"])
        np.testing.assert_array_equal(a["index"].to_numpy(), np.repeat(np.arange(n), t))
        np.testing.assert_array_equal(a["score"].to_numpy().reshape(n, t), data[:, i, :])
        messages.append(np.array(a["response"].to_pylist(), dtype=object).reshape(n, t))
        prompts.append(a["prompt"].to_pylist())
    assert prompts[0] == prompts[1]
    blank = dup = cross = loose = pooled = 0
    for j in range(n):
        first, second = set(), set()
        for resp in messages:
            row = resp[j]
            blank += sum(not s.strip() for s in row)
            dup += t - len(set(row))
            cross += len(set(row[:10]) & set(row[10:20]))
            loose += len(set(map(normalize, row[:10])) & set(map(normalize, row[10:20])))
            first.update(row[:10])
            second.update(row[10:20])
        pooled += len(first & second)
    changes = (np.diff(data.astype(int), axis=2) != 0).sum(2)
    return dict(
        pool=name,
        rows=data.size,
        blank=blank,
        within_arm_duplicates=dup,
        exact_cross_window=cross,
        normalized_cross_window=loose,
        cross_window_any_arm=pooled,
        arms_with_both_grades=int((changes > 0).sum()),
        single_switch=int((changes == 1).sum()),
    )


if __name__ == "__main__":
    sys.addaudithook(deny)
    verify()
    d = pd.DataFrame([audit(n) for n in ("aime26", "olympiad_physics")])
    d.to_csv(OUT.parent / "mix_pair_audit/response_checks.csv", index=False)
    print(d.to_string(index=False))
