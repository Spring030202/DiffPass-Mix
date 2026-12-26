"""Sanity checks that run even before the full path replay."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_cost_reference_tables():
    expected = ROOT / "expected"
    tables = list(expected.rglob("*.csv"))
    assert len(tables) == 14
    for table in tables:
        other = ROOT / "outputs/mix_cost_v1" / table.relative_to(expected)
        pd.testing.assert_frame_equal(
            pd.read_csv(table),
            pd.read_csv(other),
            check_exact=False,
            rtol=1e-9,
            atol=1e-10,
        )


def test_independent_summary():
    frame = pd.read_csv(ROOT / "expected_i1/metrics.csv")
    assert len(frame) == 840 and frame.method.nunique() == 15
    assert (frame.reads <= frame.cap).all() and (frame.prior_reads <= frame.cap).all()
    rows = frame.loc[frame.method == "Mix"]
    assert (len(rows), rows.paths.sum(), rows.independent.sum()) == (56, 232000, 46)
    assert rows.loc[rows.independent, "paths"].sum() == 188000
    audit = pd.read_csv(ROOT / "expected_i1/audit.csv")
    main = audit.loc[audit.primary & audit.independent]
    assert main.groupby(["method", "verdict"]).size().to_dict() == {
        ("Mix-R", "tie"): 2,
        ("Mix-R", "worse"): 6,
        ("Mix-R (shrink)", "tie"): 3,
        ("Mix-R (shrink)", "worse"): 5,
    }
