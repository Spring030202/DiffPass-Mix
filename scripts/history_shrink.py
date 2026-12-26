from dataclasses import dataclass
import numpy as np
from diffpass.riskfirst import weights

@dataclass
class Calibration:
    cross: np.ndarray
    square: np.ndarray

    @classmethod
    def empty(cls, r):
        return cls(np.zeros(r), np.zeros(r))

    def coefficient(self):
        ratio = np.divide(
            self.cross, self.square, where=self.square > 0, out=np.zeros_like(self.cross)
        )
        return ratio.clip(0, 1)

    def update(self, d, observed, correction):
        self.cross += (d * observed * correction).sum(1)
        self.square += (d * d * correction).sum(1)

def paid_pairs(a, model, k):
    """Reconstruct D and the correction from the paid ledger only."""
    complete = ((a.successes == k) | (a.failures == 1)).all(2)
    np.testing.assert_array_equal(complete.sum(1), a.complete)
    passed = (a.successes == k).astype(np.int8)
    observed = np.where(complete, passed[:, :, 1] - passed[:, :, 0], 0)
    p = np.minimum(1.0, weights(model, "pair") * a.threshold[:, None])
    assert np.all((0 < p) & (p <= 1))
    return observed, complete / p, p

def score(prediction, observed, correction, p, paid):
    residual = (observed - prediction) * correction
    n = observed.shape[1]
    return ((prediction + residual).mean(1), paid, ((1 - p) * residual**2).sum(1) / n**2)
