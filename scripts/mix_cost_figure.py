"""Compact comparison chart for the fixed candidate and the shrinkage ablation."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "outputs/mix_cost_v1"


def main():
    ref = pd.read_csv(OUT / "metrics.csv")
    after = pd.read_csv(OUT / "center/metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.35))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.72, bottom=0.22, wspace=0.24)
    fig.patch.set_facecolor("white")
    color = ["#8598ac", "#df9045", "#087d77", "#53448f"]
    for ax, rate in zip(axes, [10, 20]):
        df = after.query("panel=='main' and pair==2 and k==10 and rate==@rate").set_index("method")
        values = df.loc[["Mix", "FlatCost", "Mix-R", "Mix-R (shrink)"], "rmse_pp"].to_numpy()
        xpos = np.arange(4)
        ax.bar(xpos, values, width=0.63, color=color, zorder=3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4e9ed", linewidth=0.7)
        ax.set_xticks(xpos, ["Mix", "FlatCost", "Mix-R", "Mix-R\n+ shrink"])
        ax.tick_params(axis="both", length=0, labelcolor="#324159", labelsize=10, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for x, v in enumerate(values):
            ax.text(
                x,
                v + values.max() * 0.032,
                format(v, ".3f"),
                ha="center",
                color="#263447",
                fontsize=10,
                weight="bold",
            )
        ax.set_ylim(0, values.max() * 1.2)
        ax.set_title(
            f"{rate}% budget   /   {rate * 128 // 10} reads per window",
            loc="left",
            fontsize=11,
            pad=9,
            color="#324159",
        )
        assert (
            ref.query("panel=='main' and pair==2 and k==10 and rate==@rate").paths == 50000
        ).all()
    fig.text(
        0.04,
        0.924,
        "F1 pair 2   /   Error in the estimated all-pass gap",
        fontsize=16,
        weight="bold",
        color="#182d46",
    )
    fig.text(
        0.04,
        0.857,
        "RMSE in percentage points, lower is better. Panels use different scales.",
        fontsize=10.5,
        color="#354a5f",
    )
    fig.text(
        0.04,
        0.047,
        "Post-hoc ablation   •   64 fixed tasks, k = 10   •   20,000 paired draws per budget   •   Same read order for both Mix-R variants",
        size=9,
        color="#425b71",
    )
    fig.savefig(OUT / "rmse.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
