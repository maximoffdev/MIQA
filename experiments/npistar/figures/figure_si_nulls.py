"""Supplementary figure: proposed experimental fingerprints do not discriminate
(run in the prep environment, python -I).

a: pyramidalization of C'(i) towards O(i-1) vs -V_ee^X(O...C') for trans residues with
   d < 4 A (phase3/contacts_annotated.csv);
b: rank correlation of pyramidalization with each term, raw and as partial correlation
   given geometry (d, theta) or all covariates (phase3/pyramidalization_partials.csv);
c: variance in 13C' shifts explained beyond a base model (residue types, DSSP, phi/psi),
   per added term (phase3/cprime_shift_r2.csv, all residues with shifts).
Writes figures/fig_si_nulls.{pdf,png}.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import plot_style as pps
from common.paths import OUTPUT, RESULTS

FIG = f"{OUTPUT}/"
MM = 1 / 25.4
XC, CL = pps.bar_color(0), pps.bar_color(1)
TERMS = [
    ("v_xc", "V$^X_{ee}$\natoms", XC),
    ("v_cl", "V$_{cl}$\natoms", CL),
    ("group_v_xc", "V$^X_{ee}$\nC=O", XC),
    ("group_v_cl", "V$_{cl}$\nC=O", CL),
]

pps.apply(pps.PRINT_SCALE)
fig, axes = plt.subplots(
    1,
    3,
    figsize=(183 * MM, 62 * MM),
    gridspec_kw={"wspace": 0.75, "width_ratios": [1.1, 1, 1.2]},
)

# ---- a: raw data ----
ax = axes[0]
pps.style_axes(ax)
d = pd.read_csv(
    RESULTS / "05_proteins/residue_contacts.csv.gz",
    usecols=["cis", "d", "v_xc", "pyramidalization", "b_c"],
    keep_default_na=False,
    low_memory=False,
)
d = d[(d.cis.astype(str) == "False") & (d.d < 4.0)]
d = d[pd.to_numeric(d.b_c, errors="coerce").notna()]
x, y = -d.v_xc.to_numpy(), d.pyramidalization.to_numpy() * 1000
hb = ax.hexbin(
    x,
    y,
    gridsize=45,
    bins="log",
    cmap=pps.DENSITY_CMAP,
    mincnt=1,
    extent=(0, 5, -60, 60),
    linewidths=0,
)
ax.axhline(0, color=pps.GRID, lw=0.7, zorder=0)
ax.set_xlim(0, 5)
ax.set_ylim(-60, 60)
ax.set_xlabel("−V$^X_{ee}$(O···C′) [kcal/mol]")
ax.set_ylabel("pyramidalization of C′ [mÅ]")
pps.labelled_colorbar(hb, ax, "residues")
pyr = pd.read_csv(RESULTS / "05_proteins/pyramidalization_partials.csv")
allrow = pyr[(pyr.subset == "all") & (pyr.term == "v_xc")].iloc[0]
pps.stats_box(
    ax,
    [
        f"ρ        {allrow.rho:+.2f}",
        f"partial  {allrow.partial_all:+.2f}",
        f"n = {int(allrow.n):,}",
    ],
)
pps.panel_title(ax, "a  Pyramidalization")

# ---- b: correlations with and without covariates ----
ax = axes[1]
pps.style_axes(ax)
sub = pyr[pyr.subset == "all"].set_index("term")
CONDITIONS = [
    ("rho", "raw", ""),
    ("partial_geometry", "given d, θ", "///"),
    ("partial_all", "given all", "..."),
]
xs = np.arange(len(TERMS))
width = 0.26
for k, (col, label, hatch) in enumerate(CONDITIONS):
    for i, (term, _, color) in enumerate(TERMS):
        ax.bar(
            xs[i] + (k - 1) * width,
            sub.loc[term, col],
            width,
            hatch=hatch,
            label=label if i == 0 else None,
            **pps.bar_style(color),
        )
ax.axhline(0, color=pps.INK, lw=0.7)
ax.set_xticks(xs, [t[1] for t in TERMS])
ax.tick_params(axis="x", length=0, labelsize=pps.font_size(6.4))
ax.set_ylim(-0.1, 0.2)
ax.set_ylabel("Spearman ρ with pyramidalization")
legend = ax.legend(loc="upper right", handletextpad=0.3, fontsize=pps.font_size(6.4))
for handle in legend.legend_handles:
    handle.set_facecolor(pps.SURFACE)
    handle.set_edgecolor(pps.CONTEXT)
pps.panel_title(ax, "b  Correlation, raw and partial")

# ---- c: 13C' shifts ----
ax = axes[2]
pps.style_axes(ax)
r2 = pd.read_csv(RESULTS / "05_proteins/cprime_shift_r2.csv")
r2 = r2[r2.subset == "all"].set_index("added")
ADDED = [
    ("v_xc", "V$^X_{ee}$ atoms", XC),
    ("v_cl", "V$_{cl}$ atoms", CL),
    ("group_v_xc", "V$^X_{ee}$ C=O", XC),
    ("group_v_cl", "V$_{cl}$ C=O", CL),
    ("group_v_xc+group_v_cl", "both C=O", pps.CONTEXT),
    ("d+theta", "d, θ", pps.CONTEXT),
]
ys = np.arange(len(ADDED))[::-1]
for yy, (key, _, color) in zip(ys, ADDED, strict=True):
    value = 100 * r2.loc[key, "delta_r2"]
    ax.barh(yy, value, height=0.66, **pps.bar_style(color))
    ax.text(
        value + 0.02,
        yy,
        f"{value:.2f} %",
        va="center",
        ha="left",
        fontsize=pps.font_size(6.4),
        color=pps.INK_MUTED,
    )
ax.set_yticks(ys, [a[1] for a in ADDED])
ax.tick_params(axis="y", length=0, labelsize=pps.font_size(6.4))
ax.spines["left"].set_visible(False)
ax.set_xlim(0, 1.0)
ax.set_xlabel("added variance of δ(¹³C′) [%]")
base = r2.base_r2.iloc[0]
pps.stats_box(
    ax, [f"base R²  {base:.2f}", f"n = {int(r2.n.iloc[0]):,}"], loc="upper right"
)
pps.panel_title(ax, "c  ¹³C′ chemical shifts")

for suffix in ("pdf", "png"):
    fig.savefig(FIG + f"fig_si_nulls.{suffix}", **pps.SAVEFIG)
print(f"a: {len(d)} residues; b, c from the analysis CSVs")
