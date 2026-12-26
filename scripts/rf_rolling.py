import numpy as np
from diffpass.riskfirst import beta

def pooled(s, f, k):
    return beta(
        np.repeat(s.sum(-1, keepdims=True), 2, axis=-1),
        np.repeat(f.sum(-1, keepdims=True), 2, axis=-1),
        k,
    )
