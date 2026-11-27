"""Supplementary figure: collagen stability follows ring preorganization, not the folded
contact energy (run in the prep environment, python -I).

15 (Xaa-Yaa-Gly)9 variants relaxed with UMA on the 3B0S helix (phase4/variants_summary.csv
from phase4_collagen.py). T_m: Shoulders & Raines 2009, Table 2 ((XaaYaaGly)10; ranges at
their midpoint); variants without a triple helix in a separate band.
a: preorganization cost per triplet, -RT ln[p_endo(Xaa) p_exo(Yaa)], from the pucker
   populations of the free residues (trans Ac-Xaa-OMe, UMA);
b: exchange-correlation of the Yaa contact, O(Xaa)...C'(Yaa) C=O groups, in the folded helix.
Chloroproline variants are drawn open: UMA gets the clp pucker preference wrong.
Writes figures/fig_si_collagen.{pdf,png}.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import plot_style as pps
from common.paths import OUTPUT, RESULTS

FIG = f"{OUTPUT}/"
MM = 1 / 25.4
RESIDUE = {
    "P": "Pro",
    "O": "Hyp",
    "o": "hyp",
    "F": "Flp",
    "f": "flp",
    "C": "Clp",
    "c": "clp",
}
NO_HELIX_Y = 15.0
# labels placed left of their point where they would collide
LEFT_LABELS = {("minus_group_v_xc_Y", "OOG")}
# label offsets (points) overriding the default where labels would collide
LABEL_OFFSET = {("penalty", "cCG"): (4, 3)}

pps.apply(pps.PRINT_SCALE)
v = pd.read_csv(RESULTS / "06_collagen/variants_summary.csv", index_col=0)
v["helix"] = np.isfinite(v.Tm)
v["chloro"] = v.index.str.contains("C|c")
v["name"] = [f"{RESIDUE[k[0]]}-{RESIDUE[k[1]]}" for k in v.index]
v["y"] = np.where(v.helix, v.Tm, NO_HELIX_Y)
v["minus_group_v_xc_Y"] = -v.group_v_xc_Y

fig, axes = plt.subplots(
    1, 2, figsize=(140 * MM, 66 * MM), sharey=True, gridspec_kw={"wspace": 0.12}
)
for ax, letter, col, xlabel, title in (
    (
        axes[0],
        "a",
        "penalty",
        "preorganization cost [kcal/mol per triplet]",
        "Ring preorganization",
    ),
    (
        axes[1],
        "b",
        "minus_group_v_xc_Y",
        "−V$^X_{ee}$, Yaa contact (C=O groups) [kcal/mol]",
        "Contact in the folded helix",
    ),
):
    pps.style_axes(ax)
    ax.axhspan(
        NO_HELIX_Y - 9, NO_HELIX_Y + 9, color=pps.GRID, alpha=0.35, lw=0, zorder=0
    )
    # no-helix variants: staggered within their band, labels alternating above / below
    y = v.y.copy()
    label_dy = pd.Series(3.0, index=v.index)
    for k, key in enumerate(v[~v.helix].sort_values(col).index):
        y[key] = NO_HELIX_Y + (3.5 if k % 2 else -3.5)
        label_dy[key] = 3.0 if k % 2 else -8.0
    for key, r in v.iterrows():
        color = pps.series_color(0) if r.helix else pps.CONTEXT
        ax.scatter(
            r[col],
            y[key],
            s=26,
            zorder=3,
            linewidth=0.8,
            facecolor=pps.SURFACE if r.chloro else color,
            edgecolor=color if r.chloro else pps.SURFACE,
        )
        if col != "penalty" and not r.helix:
            continue  # nearly identical x in b; the no-helix variants are labelled in a
        dx, ha = (-3, "right") if (col, key) in LEFT_LABELS else (3, "left")
        dx, dy = LABEL_OFFSET.get((col, key), (dx, label_dy[key]))
        ax.annotate(
            r["name"],
            (r[col], y[key]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=pps.font_size(5.4),
            color=pps.INK_MUTED,
        )
    rho_all = spearmanr(v.Tm, -v[col] if col == "penalty" else v[col])[0]
    helix = v[v.helix]
    rho_helix = spearmanr(helix.Tm, -helix[col] if col == "penalty" else helix[col])[0]
    lines = [f"ρ all (15)    {rho_all:+.2f}", f"ρ helix (8)   {rho_helix:+.2f}"]
    if col == "penalty":
        p = mannwhitneyu(
            v[~v.helix].penalty, helix.penalty, alternative="greater"
        ).pvalue
        lines.append(f"no helix > helix p = {p:.3f}")
    pps.stats_box(
        ax,
        [s.replace("-", "−") for s in lines],
        loc="upper right" if col == "penalty" else "upper left",
    )
    ax.set_xlabel(xlabel)
    pps.panel_title(ax, f"{letter}  {title}")
axes[0].set_ylabel("T$_m$ [°C]")
axes[0].set_yticks([NO_HELIX_Y, 40, 60, 80, 100], ["no helix", "40", "60", "80", "100"])
axes[0].set_ylim(2, 108)
for suffix in ("pdf", "png"):
    fig.savefig(FIG + f"fig_si_collagen.{suffix}", **pps.SAVEFIG)
v[["name", "Tm", "penalty", "group_v_xc_Y", "v_xc_Y", "chloro"]].to_csv(
    FIG + "source_data/si_collagen.csv"
)
print(
    v[["name", "Tm", "penalty", "group_v_xc_Y"]]
    .round(2)
    .sort_values("penalty")
    .to_string()
)
