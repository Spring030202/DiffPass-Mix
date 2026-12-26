import numpy as np
from diffpass.riskfirst import GRID, Forecast

def posterior(s, f, k=10):
    """Batched counterpart of bivariate for stopped, unequal-length histories."""
    r, n, _ = s.shape
    h = np.empty((r, n, 2))
    c = np.empty_like(h)
    diffvar = np.empty((r, n))
    q = GRID
    qk = q**k
    features = np.stack((qk, (1 - qk) / (1 - q)), axis=1)
    # Integrate rank-one task likelihoods by matrix products; no R*N*G^2 tensor.
    for start in range(0, r, 64):
        idx = slice(start, start + 64)
        z = s[idx, ..., None] * np.log(q) + f[idx, ..., None] * np.log1p(-q)
        like = np.exp(z - z.max(-1, keepdims=True))
        prior = np.full((len(z), 1, 2, len(q)), 1 / len(q))
        active = ((s[idx] + f[idx]) > 0)[..., None]
        for _ in range(8):
            raw = like * prior
            count = (raw / raw.sum(-1, keepdims=True) * active).sum(1, keepdims=True) + 0.5
            prior = count / count.sum(-1, keepdims=True)
        a, b = like[:, :, 0], like[:, :, 1]
        marg = prior[:, 0, 0, :, None] * prior[:, 0, 1, None, :]
        pi = marg
        seen = active.any(2)
        for _ in range(12):
            norm = ((a @ pi) * b).sum(-1, keepdims=True)
            count = pi * (a.transpose(0, 2, 1) @ (b * seen / norm))
            pi = (count + 12 * marg) / (seen.sum(1, keepdims=True) + 12)
        x = (a @ pi) * b
        norm = x.sum(-1, keepdims=True)
        y = (b @ pi.transpose(0, 2, 1)) * a
        post = np.stack((y / norm, x / norm), axis=2) @ features
        h[idx] = post[:, :, :, 0]
        c[idx] = post[:, :, :, 1]
        both = (((a * qk) @ pi) * (b * qk)).sum(-1) / norm[:, :, 0]
        diffvar[idx] = h[idx].sum(2) - 2 * both - (h[idx, :, 1] - h[idx, :, 0]) ** 2
    assert diffvar.min() > -1e-9 and np.isfinite(h).all()
    return Forecast(h, c), np.maximum(0.001, diffvar)
