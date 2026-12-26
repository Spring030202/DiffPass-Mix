"""Question-only inventory. No access to prediction or score columns."""

from collections import Counter
import json
import pyarrow.parquet as pq
from mix_independent_fetch import CACHE, OUT, sha

POOLS = {
    "codecontests": (140, 100),
    "imo-answerbench": (400, 64),
    "olympiad_physics": (236, 64),
    "hmmt-nov-2025": (30, 64),
    "aime26": (30, 64),
}


def scan():
    jobs = json.loads((OUT / "sources.json").read_text())
    assert len(jobs) == 12
    for j in jobs:
        assert sha(CACHE / j["local"]) == j["sha256"]
    rows = []
    audit = []
    for name, (n, t) in {**POOLS, "lcb_v5": (880, 6)}.items():
        both = []
        for arm in "AB":
            p = CACHE / (name + "_" + arm + ".parquet")
            if name == "codecontests":
                x = pq.read_table(p, columns=["question", "orig_dset_split", "orig_dset_idx"])
                assert x.num_rows == n
                prompts = [
                    (f"{r['orig_dset_split']}/{r['orig_dset_idx']}", r["question"])
                    for r in x.to_pylist()
                ]
            else:
                x = pq.read_table(p, columns=["prompt", "extra_info.index"])
                assert x.num_rows == n * t
                ids = x["index"].to_pylist()
                assert Counter(ids) == Counter({i: t for i in range(n)})
                prompts = [(str(i), q) for i, q in zip(ids, x["prompt"].to_pylist())]
            both.append(prompts)
        assert both[0] == both[1]
        byid = dict(both[0])
        assert len(byid) == n and len({str(m) for m in byid.values()}) == n
        assert all(byid[i] == v for i, v in both[0])
        audit.append(dict(name=name, n=n, repeats=t, matching_prompt=True, eligible=t >= 20))
        if t < 20:
            continue
        for uid, q in byid.items():
            if name != "codecontests":
                msgs = [m["content"] for m in q if m["role"] == "user"]
                assert len(msgs) == 1
                q = msgs[0]
            rows.append(dict(pool=name, uid=uid, text=q))
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    dest = CACHE / "questions.jsonl"
    if dest.exists():
        assert payload == dest.read_text()
    else:
        dest.write_text(payload)
    print(sha(dest), len(rows), audit)
    return audit


if __name__ == "__main__":
    scan()
