"""Diagram of the AIME first-pair cost certificate, using frozen evidence only."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

D = Path(__file__).resolve().parents[1] / "outputs/mix_pair_audit"
t = pd.read_csv(D / "aime/task_evidence.csv")
stats = pd.read_csv(D / "aime/strata.csv")
bound = pd.read_csv(D / "aime/prefix_bounds.csv")
plt.rcParams["font.sans-serif"] = [
    "Hiragino Sans GB",
    "Noto Sans CJK SC",
    "Arial Unicode MS",
    "DejaVu Sans",
]
fig, ax = plt.subplots(figsize=(11, 5.9))
fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
ax.set(xlim=(0, 1100), ylim=(0, 590))
ax.axis("off")
navy = "#172f46"
muted = "#455e70"
orange = "#bd4c15"
teal = "#08736a"
gray = "#edf2f5"


def txt(x, y, s, size=11, color=navy, align="left", weight="normal"):
    ax.text(x, y, s, ha=align, va="center", fontsize=size, color=color, fontweight=weight)


def box(x, y, w, h, c):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=6", linewidth=0, facecolor=c
        )
    )


txt(38, 553, "为什么 PairStrata 一定会读到决定胜负的题？", 20, weight="bold")
txt(
    40,
    512,
    "AIME 2026   /   首对窗口   /   每窗 120 次读取   /   每格为一道题的归档索引，从 0 开始",
    12,
    muted,
)
for j, (title, x) in enumerate(
    [("分层", 43), ("第二窗的全过状态", 172), ("最少读完", 740), ("对真实差值的贡献", 890)]
):
    txt(x, 465, title, 11, muted)
for row in stats.itertuples():
    i = row.stratum
    y = 423 - 49 * (i - 1)
    sub = t[t.stratum == i].sort_values(["rank_weight", "index"], ascending=[False, True])
    txt(44, y, f"第 {i} 层", 13, teal if i <= 2 else muted)
    for j, a in enumerate(sub.itertuples()):
        x = 172 + j * 103
        color = (teal if a.w2_B else orange) if a.w2_A else gray
        box(x, y - 19, 95, 38, color)
        txt(x + 47.5, y, str(a.index), 12, navy if color == gray else "white", "center")
    txt(762, y, f"{row.guaranteed} / 5", 13, teal if i <= 2 else navy, "center")
    value = sub.w2_true.sum() / 30 * 100
    txt(
        936, y, "-3.33 个百分点" if value < 0 else "0", 13, orange if value < 0 else muted, "center"
    )
for x, label, c in [
    (42, "两侧全过", teal),
    (222, "仅 A 全过", orange),
    (408, "两侧均未全过", gray),
]:
    box(x, 123, 25, 18, c)
    txt(x + 35, 132, label, 11, muted)
txt(735, 132, "颜色仅用于事后解释", 11, muted)
box(34, 22, 1032, 76, "#e9f5f3")
assert bound.iloc[18].max_cost == 118
txt(
    54,
    73,
    "前 19 个抽样位置包括第 1、2 层全部 10 题，最坏情况下也只用 118 次读取。",
    13,
    teal,
    weight="bold",
)
txt(
    54,
    44,
    "7 个全过结果都在这两层。索引 15 是唯一两侧得分不同的题，第一窗两侧都没能全过。",
    11,
    navy,
)
fig.savefig(D / "aime_coverage.png", dpi=130)
