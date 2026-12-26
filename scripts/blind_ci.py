from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "outputs/blind/ci"

FILE = OUT / "calibration.json"

Z = 1.95996398454

def multiplier():
    """Use the saved scalar without accessing any development or target observations."""
    c = float(json.loads(FILE.read_text())["multiplier"])
    if not np.isfinite(c) or c < Z:
        raise ValueError("invalid multiplier")
    return c

def _se(variance):
    v = np.asarray(variance, dtype=float)
    if not np.isfinite(v).all() or (v < 0).any():
        raise ValueError("finite nonnegative Mix variance required after the first window")
    return np.sqrt(v)

def _scale(variance, n, census=False):
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("n must be the positive number of questions")
    known = np.asarray(census)
    if known.dtype.kind != "b":
        raise TypeError("census must be a boolean from the paid ledger")
    return np.where(known, 0.0, np.maximum(_se(variance), 1.0 / n))

def radius(variance, n, *, census=False):
    """Set census only for fully resolved arms. Zero variance alone is insufficient."""
    return multiplier() * _scale(variance, n, census)

def _bounds(estimate, r):
    e = np.asarray(estimate, dtype=float)
    if not np.isfinite(e).all():
        raise ValueError("nonfinite Mix estimate")
    return e - r, e + r

def calibrated(estimate, variance, n, *, census=False):
    return _bounds(estimate, radius(variance, n, census=census))

def wald(estimate, variance):
    return _bounds(estimate, Z * _se(variance))
