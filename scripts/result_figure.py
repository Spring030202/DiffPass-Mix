"""Compare RMSE at identical budgets within each pool, using archived MSEs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def rows():
    cost = pd.read_csv(ROOT / "expected/contrasts.csv")
    for rate in (10, 20):
        match = cost.loc[
            (cost.panel == "main")
            & (cost.pair == 2)
            & (cost.k == 10)
            & (cost.rate == rate)
            & (cost.candidate == "Mix-R")
            & cost.at_min
        ]
        assert len(match) == 1
        row = match.iloc[0]
        yield "CFD · F1 002", rate, row.control, row.control_mse, row.mix_mse
    independent = pd.read_csv(ROOT / "expected_i1/audit.csv")
    for pool, name in [
        ("codecontests", "CodeContests"),
        ("hmmt-nov-2025", "HMMT Nov 2025"),
        ("olympiad_physics", "Olympiad Physics"),
        ("aime26", "AIME 2026"),
    ]:
        for rate in (15, 20):
            match = independent.loc[
                (independent.pool == pool)
                & independent.primary
                & independent.independent
                & (independent.rate == rate)
                & (independent.method == "Mix-R")
            ]
            assert len(match) == 1
            row = match.iloc[0]
            label = "Full census" if row.census else row.baseline
            yield name, rate, label, row.baseline_mse, row.mse


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig = plt.figure(figsize=(11.2, 6.15), facecolor="white")
    ax = fig.add_axes([0.286, 0.136, 0.395, 0.705])
    ink, muted, control, method = "#152e43", "#486177", "#375579", "#b44626"
    fig.text(
        0.042,
        0.937,
        "Mix-R and the strongest original method",
        fontsize=17,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.042,
        0.886,
        "RMSE in percentage points    /    Lower is better    /    Compare within each row",
        fontsize=10.5,
        color=muted,
    )
    ax.set_xlim(-0.07, 4.7)
    ax.set_ylim(-0.68, 12.75)
    ax.set_yticks([])
    ax.tick_params(axis="x", colors=muted, length=0)
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(5))
    ax.grid(axis="x", color="#dce6ed", lw=0.75)

    def label(x, y, text, color=ink, weight="normal", size=10, align="left"):
        ax.text(
            x,
            y,
            text,
            va="center",
            ha=align,
            transform=ax.get_yaxis_transform(),
            color=color,
            fontsize=size,
            weight=weight,
            clip_on=False,
        )

    label(-0.62, 12.3, "DEVELOPMENT", muted, "bold", 9)
    label(-0.62, 9.1, "INDEPENDENT", muted, "bold", 9)
    label(0.992, 12.3, "Best original", control, "bold", 9)
    label(1.385, 12.3, "Best", control, "bold", 9, "right")
    label(1.60, 12.3, "Mix-R", method, "bold", 9, "right")
    for i, (task, rate, name, best, ours) in enumerate(rows()):
        y = 11.22 - i if i < 2 else 9.98 - i
        if i in (4, 6, 8):
            ax.axhline(
                y + 0.5, xmin=-0.62, xmax=1.60, clip_on=False, color="#e4ebf2", lw=0.65
            )
        x0, x1 = np.sqrt([best, ours]) / 10
        ax.plot([x0, x1], [y, y], lw=1.9, color="#9badbe", zorder=2)
        ax.scatter(
            x0,
            y,
            marker="o",
            s=61,
            facecolor="white",
            edgecolor=control,
            lw=1.8,
            zorder=3,
        )
        ax.scatter(
            x1,
            y,
            marker="D",
            s=23,
            facecolor=method,
            edgecolor="white",
            lw=0.6,
            zorder=4,
        )
        label(-0.62, y, task if i % 2 == 0 else "", weight="bold")
        label(-0.046, y, f"{rate}%", muted, align="right")
        label(0.992, y, name, control, size=9)
        for x, v, c in [(1.385, x0, control), (1.60, x1, method)]:
            label(x, y, f"{v:.3f}", c, "bold", 10, "right")
    fig.text(
        0.042,
        0.034,
        "Open circle = best of 13 original methods     •     Diamond = Mix-R     •     Full census = all outcomes determined",
        color=muted,
        fontsize=9,
    )
    fig.savefig(ROOT / "docs/benchmark.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
