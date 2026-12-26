import math

def coverage_stats(covered, nominal=0.95):
    n = len(covered)
    if not n:
        return dict(
            covered_count=0,
            coverage=None,
            coverage_se=None,
            wilson_low=None,
            wilson_high=None,
            undercoverage=None,
        )
    p, z = sum(covered) / n, 1.959963984540054
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return dict(
        covered_count=sum(covered),
        coverage=p,
        coverage_se=math.sqrt(p * (1 - p) / n),
        wilson_low=max(0.0, mid - radius),
        wilson_high=min(1.0, mid + radius),
        undercoverage=mid + radius < nominal,
    )
