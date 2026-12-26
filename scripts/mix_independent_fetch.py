"""Download public archives by revision, without opening any answer or grade."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/mix_independent_v1"
CACHE = ROOT / "cache/official/mix_independent_v1"


def sha(file):
    h = sha256()
    with open(file, "rb") as source:
        for block in iter(lambda: source.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def fetch(job):
    final = CACHE / job["local"]
    if final.exists():
        assert sha(final) == job["sha256"]
        return
    url = (
        "https://huggingface.co/datasets/"
        + job["repo"]
        + "/resolve/"
        + job["revision"]
        + "/"
        + job["filename"]
    )
    tmp = final.with_suffix(".partial")
    for step in range(4):
        try:
            with requests.get(
                url + ["", "?download=true", "?download=1", ""][step], stream=True, timeout=(15, 90)
            ) as r:
                if r.status_code != 200:
                    raise OSError("status " + str(r.status_code))
                with open(tmp, "wb") as dest:
                    for part in r.iter_content(1024 * 256):
                        dest.write(part)
            if tmp.stat().st_size != job["size"] or sha(tmp) != job["sha256"]:
                raise ValueError("asset integrity")
            tmp.replace(final)
            print("Verified", final.name, job["size"], flush=True)
            return
        except Exception as e:
            print("Retry", step, final.name, type(e).__name__, str(e)[:10], flush=True)
            time.sleep(step + 1)
    raise RuntimeError("unavailable " + final.name)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    sources = OUT / "sources.json"
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, json.loads(sources.read_text())))


if __name__ == "__main__":
    main()
