import numpy as np

def decide(fit, pairvar, cap):
    var = np.maximum(0.001, fit.mean * (1 - fit.mean))
    c = fit.cost
    w = np.sqrt(var / c)
    lo = np.zeros(len(w))
    hi = 1 / w.min((1, 2))
    for _ in range(24):
        scale = (lo + hi) / 2
        fits = (np.minimum(1, w * scale[:, None, None]) * c).sum((1, 2)) <= cap
        lo = np.where(fits, scale, lo)
        hi = np.where(fits, hi, scale)
    price = 1 / hi[:, None] ** 2

    def objective(v, c, price):
        p = np.minimum(1.0, np.sqrt(v / (price * c)))
        return (1 / p - 1) * v + p * c * price

    singles = objective(var, c, price[:, :, None]).sum(2)
    paired = objective(pairvar, c.sum(2), price)
    group = paired < singles - 1e-10
    return group, w, np.sqrt(pairvar / c.sum(2))
