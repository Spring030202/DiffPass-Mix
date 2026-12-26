"""Blind task overlap audit. The sole new-data input is a stem-only JSONL.

All rows are retained. Candidate matches are for reporting and never control
sampling, admission, thresholds or scoring. No solver outputs are accessed.
"""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from external_overlap import CACHE, Item, released, external, table
from pros_source import raw as wsc_rows

ROOT = Path(__file__).resolve().parents[1]
INPUT = CACHE / "mix_independent_v1/questions.jsonl"
OUT = ROOT / "outputs/mix_independent_v1/overlap"
COSINE = 0.65
CONTAIN = 0.85
MINLEN = 100
BLOCK = 48


def require(flag, description):
    if not flag:
        raise ValueError(description)


def digest(data):
    return sha256(data).hexdigest()


def deny(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.bind"):
        raise RuntimeError("offline overlap audit")


def strings(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return " ".join(strings(v) for v in value.values())
    if isinstance(value, list):
        return " ".join(strings(v) for v in value)
    return ""


def science_and_tools():
    # Existing attribution uses task metadata only; never open simulation arrays.
    for split in ("dev", "test"):
        p = CACHE / f"science/scicode/eval/data/problems_{split}.jsonl"
        for line in p.read_text().splitlines():
            q = json.loads(line)
            yield Item("scicode_" + split, str(q["problem_id"]), q["problem_description_main"])
    p = CACHE / "science/cfd/CFDCodeBench/PDE_Benchmark/prompt/PDE_TASK_QUESTION_ONLY.json"
    for uid, q in json.loads(p.read_text()).items():
        yield Item("cfdcodebench", uid, strings(q))
    for line in (CACHE / "streamline_tasks/tasks.jsonl").read_text().splitlines():
        q = json.loads(line)
        yield Item("streamline", q["task_id"], q["prompt"])
    for domain in ("retail", "airline"):
        path = CACHE / f"tau2/data/tau2/domains/{domain}/tasks.json"
        for q in json.loads(path.read_text()):
            yield Item("tau2_" + domain, str(q["id"]), strings(q["user_scenario"]["instructions"]))
    path = CACHE / "bf_banking/claude-opus-4-5_sierra_2026-02-26.json"
    with path.open() as fh:
        # Decode the top-level tasks array in the existing public archive only.
        head = ""
        while True:
            part = fh.read(65536)
            require(part, "missing task metadata")
            head += part
            marker = re.search(r'"tasks"\s*:\s*(?=\[)', head)
            if marker:
                try:
                    tasks, _ = json.JSONDecoder().raw_decode(head, marker.end())
                    break
                except json.JSONDecodeError:
                    pass
    require(len(tasks) == 97, "previous banking count")
    for q in tasks:
        yield Item("tau2_banking", str(q["id"]), strings(q["user_scenario"]["instructions"]))


def previous():
    yield from released()
    olymp = {}
    for item in external():
        require(olymp.setdefault(item.uid, item) == item, "old OlymMATH stem drift")
    require(len(olymp) == 400, "old OlymMATH count")
    for q in olymp.values():
        yield Item("olymmath_" + q.bank, q.uid, q.text)
    for split in ("test", "validation", "dev"):
        p = CACHE / f"blind/{split}.parquet"
        for i, row in enumerate(table(p, ["question"])):
            yield Item("mmlu_college_math_" + split, str(i), row["question"])
    for row in wsc_rows():
        yield Item("wsc_fixed", str(row["idx"]), row["text"])
    yield from science_and_tools()


def reference():
    for row in table(CACHE / "risk5_math/problems/math_problems.parquet", ["unique_id", "problem"]):
        yield Item("math_reference", str(row["unique_id"]), row["problem"])
    for row in table(CACHE / "blind_archive/ref.parquet", ["problem_idx", "problem"]):
        yield Item("hmmt_feb24_reference", str(row["problem_idx"]), row["problem"])


def read_new():
    data = INPUT.read_bytes()
    rows = []
    seen = set()
    for line in data.decode("utf-8").splitlines():
        r = json.loads(line)
        require(set(r) == {"pool", "uid", "text"}, "unexpected columns in new input")
        q = Item(r["pool"], str(r["uid"]), r["text"])
        require(
            isinstance(q.bank, str) and q.bank and isinstance(q.text, str) and q.norm(),
            "empty stem",
        )
        require((q.bank, q.uid) not in seen, "duplicate input identifier")
        seen.add((q.bank, q.uid))
        rows.append(q)
    require(rows, "no candidate stems")
    return rows, digest(data)


def platform_id(q):
    uid = q.uid.lower()
    at = re.search(r"(?:^|[^a-z0-9])((?:abc|arc|agc)\d{3}_[a-z0-9]+)(?![a-z0-9])", uid)
    lc = re.search(r"(?:^|[^a-z0-9])leetcode[/:_. -]+(\d+)(?!\d)", uid)
    if at:
        return "atcoder/" + at[1]
    if lc:
        return "leetcode/" + str(int(lc[1]))
    return None


def write_csv(name, rows, fields):
    with (OUT / name).open("w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)


def stem_hashes(q):
    return dict(
        pool=q.bank,
        uid=q.uid,
        stem_sha256=digest(q.text.encode()),
        normalized_sha256=digest(q.norm().encode()),
        normalized_length=len(q.norm()),
    )


PAIR_FIELDS = [
    "relation",
    "pool",
    "uid",
    "other_pool",
    "other_uid",
    "cosine",
    "containment",
    "flags",
]


def audit(new, old, ref):
    all_q = new + old + ref
    n = len(new)
    m = n + len(old)
    norm = [q.norm() for q in all_q]
    require(all(norm), "empty normalized stem")
    vec = TfidfVectorizer(
        analyzer="char", ngram_range=(5, 5), lowercase=False, norm="l2", dtype=np.float64
    )
    matrix = vec.fit_transform(norm)
    binary = matrix.copy()
    binary.data[:] = 1
    lengths = np.array([len(s) for s in norm])
    counts = np.diff(binary.indptr)
    exact = defaultdict(list)
    platform = defaultdict(list)
    for j, (q, t) in enumerate(zip(all_q, norm, strict=True)):
        exact[t].append(j)
        key = platform_id(q)
        if key:
            platform[key].append(j)
    pools = np.array([q.bank for q in new])
    bypool = {
        bank: (np.flatnonzero(pools == bank), np.flatnonzero(pools != bank)) for bank in set(pools)
    }
    flagged = []
    nearest = []
    for start in range(0, n, BLOCK):
        sel = slice(start, min(start + BLOCK, n))
        cosine = (matrix[sel] @ matrix.T).toarray().clip(0.0, 1.0)
        common = (binary[sel] @ binary.T).toarray()
        coverage = common / np.maximum(1, np.minimum(counts[sel, None], counts[None, :]))
        for i in range(sel.start, sel.stop):
            q = new[i]
            sim = cosine[i - start]
            cov = coverage[i - start]
            within, cross = bypool[q.bank]
            groups = {
                "within": within[within != i],
                "between": cross,
                "prior": np.arange(n, m),
                "reference": np.arange(m, len(all_q)),
            }
            hit = (sim >= COSINE) | (
                (cov >= CONTAIN) & (lengths >= MINLEN) & (lengths[i] >= MINLEN)
            )
            hit[exact[norm[i]]] = True
            if key := platform_id(q):
                hit[platform[key]] = True
            for relation, mask in groups.items():
                if not len(mask):
                    continue
                best = mask[np.argmax(sim[mask])]

                def record(j):
                    flags = []
                    if q.text == all_q[j].text:
                        flags.append("exact_raw")
                    if norm[i] == norm[j]:
                        flags.append("exact_normalized")
                    if key and key == platform_id(all_q[j]):
                        flags.append("platform_id")
                    if sim[j] >= COSINE:
                        flags.append("cosine")
                    if min(lengths[i], lengths[j]) >= MINLEN and cov[j] >= CONTAIN:
                        flags.append("containment")
                    return dict(
                        relation=relation,
                        pool=q.bank,
                        uid=q.uid,
                        other_pool=all_q[j].bank,
                        other_uid=all_q[j].uid,
                        cosine=round(float(sim[j]), 8),
                        containment=round(float(cov[j]), 8),
                        flags="|".join(flags),
                    )

                nearest.append(record(best))
                for j in mask[hit[mask]]:
                    if j > i:
                        flagged.append(record(j))
    return flagged, nearest


def run():
    new, sha = read_new()
    old = list(previous())
    ref = list(reference())
    require((len(old), len(ref)) == (2068, 12526), "old inventories changed")
    require(len(set((q.bank, q.uid) for q in old + ref)) == len(old) + len(ref), "duplicate old id")
    matches, nearest = audit(new, old, ref)
    OUT.mkdir(exist_ok=True, parents=True)
    fields = list(stem_hashes(new[0]))
    for name, items in [("inventory", new), ("previous", old), ("reference", ref)]:
        write_csv(name + ".csv", [stem_hashes(q) for q in items], fields)
    write_csv("matches.csv", matches, PAIR_FIELDS)
    write_csv("nearest.csv", nearest, PAIR_FIELDS)
    count = Counter(q.bank for q in new)
    summary = []
    for pool, n in count.items():
        row = dict(
            pool=pool, rows=n, unique_normalized=len({q.norm() for q in new if q.bank == pool})
        )
        for relation in ["prior", "reference", "within", "between"]:
            candidates = [
                r
                for r in matches
                if r["relation"] == relation and pool in (r["pool"], r["other_pool"])
            ]
            touched = {
                r[prefix + "uid"]
                for r in candidates
                for prefix in ["", "other_"]
                if r[prefix + "pool"] == pool
            }
            row[relation + "_exact_pairs"] = sum(
                "exact_normalized" in r["flags"] for r in candidates
            )
            row[relation + "_id_pairs"] = sum("platform_id" in r["flags"] for r in candidates)
            row[relation + "_flagged_pairs"] = len(candidates)
            row[relation + "_flagged_items"] = len(touched)
            row[relation + "_max_cos"] = max(
                (r["cosine"] for r in nearest if r["pool"] == pool and r["relation"] == relation),
                default=None,
            )
        summary.append(row)
    write_csv("summary.csv", summary, list(summary[0]))
    meta = dict(
        new_sha256=sha,
        source=INPUT.relative_to(ROOT).as_posix(),
        script_sha256=digest(Path(__file__).read_bytes()),
        previous=Counter(q.bank for q in old),
        reference=Counter(q.bank for q in ref),
        new=count,
        new_rows=len(new),
        retained=len(new),
        normalized="NFKC, casefold, retain alphanumeric",
        char_grams=5,
        cosine=COSINE,
        containment=CONTAIN,
        min_normalized_characters=MINLEN,
        policy="Retain all. Compare stems and explicit platform IDs only. No grade or response access.",
        by_relation=Counter(r["relation"] for r in matches),
        files={
            p.name: digest(p.read_bytes())
            for p in sorted(OUT.glob("*.csv"))
            if p.name
            in {
                "summary.csv",
                "inventory.csv",
                "previous.csv",
                "reference.csv",
                "matches.csv",
                "nearest.csv",
            }
        },
    )
    (OUT / "audit.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            dict(rows=meta["new_rows"], pools=count, matches=meta["by_relation"]),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    sys.addaudithook(deny)
    run()
