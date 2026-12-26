from pathlib import Path
import pandas as pd

for name in ["metrics", "comparisons", "audit"]:
    a = pd.read_csv(Path("expected_i1") / (name + ".csv"))
    b = pd.read_csv(Path("outputs/mix_independent_v1") / (name + ".csv"))
    for table in [a, b]:
        if "raw_sha256" in table:
            table.drop(columns="raw_sha256", inplace=True)
    pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-9, rtol=1e-9)
    print(name, "verified", len(a))
