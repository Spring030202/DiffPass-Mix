import numpy as np
from diffpass.data.loader import seed_for

R = 2000

def uniforms(name, n, k, start, r=R):
    return np.random.default_rng(seed_for(55391, "riskfirst", name, k, start)).random((r, n, 2))
