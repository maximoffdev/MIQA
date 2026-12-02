"""Supplementary figure: atom pair vs C=X groups (run in the prep environment, python -I).

a, b: O -> S substitution in the Newberry 2013 compounds 1-6, V_cl and V_ee^X between the
two C=X groups (the level of Fig. 6c). c, d: at the atom-pair
level V_ee^X and V_cl co-vary where ring substituents mainly change the contact
geometry (Ac-Xaa-OMe, Pandey prolines) and cannot be told apart
(results/03_model_compounds/dependent_correlations.csv, part A, pair terms).

UMA geometries, MIQA (conditioned charge model), Boltzmann-averaged trans - cis
(results/03_model_compounds/trans_minus_cis_with_exp.csv, as in Fig. 6c). K_trans/cis in D2O from
Newberry et al. 2013 (Ac-Pro-OMe: 4.6). a: electrostatic attraction of the contact atoms
X(i-1)...C'(i); b: exchange-correlation between the two C=X groups.
Writes figures/fig_si_thioamides.{pdf,png} and figures/source_data/si_thioamides.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import plot_style as pps
from common.paths import OUTPUT, RESULTS

FIG = f"{OUTPUT}/"
MM = 1 / 25.4
KT = 0.593
# Newberry 2013 numbering: donor (acyl) / acceptor (C-terminal group)
COMPOUNDS = {
    "Ac-Pro-OMe": (1, "O", "ester"),
    "thioAc-Pro-OMe": (2, "S", "ester"),
    "Ac-Pro-NMe2": (3, "O", "amide"),
    "thioAc-Pro-NMe2": (4, "S", "amide"),
    "Ac-Pro-C_S_NMe2": (5, "O", "thioamide"),
    "thioAc-Pro-C_S_NMe2": (6, "S", "thioamide"),
}
DONOR_COLOR = {"O": pps.series_color(3), "S": pps.series_color(2)}
ACCEPTOR_MARKER = {"ester": "o", "amide": "s", "thioamide": "^"}

pps.apply(pps.PRINT_SCALE)
m = pd.read_csv(
    RESULTS / "03_model_compounds/trans_minus_cis_with_exp.csv", index_col=0
)
d = m.loc[list(COMPOUNDS)].copy()
d.loc["Ac-Pro-OMe", "K"] = (
    4.6  # Newberry 2013, D2O (the ester series uses 4.8 in water)
)
d["dG_exp"] = -KT * np.log(d.K)
d["number"] = [COMPOUNDS[k][0] for k in d.index]
d["donor"] = [COMPOUNDS[k][1] for k in d.index]
d["acceptor"] = [COMPOUNDS[k][2] for k in d.index]

fig, grid = plt.subplots(
    2, 2, figsize=(140 * MM, 130 * MM), gridspec_kw={"wspace": 0.5, "hspace": 0.95}
)
axes, bottom = grid[0], grid[1]
STATS_LOC = {"group_v_cl": "lower right", "group_v_xc": "lower left"}
for ax, letter, col, label, title in (
    (axes[0], "a", "group_v_cl", "ΔV$_{cl}$(C=X···C=X)", "C=X groups: V$_{cl}$"),
    (axes[1], "b", "group_v_xc", "ΔV$^X_{ee}$(C=X···C=X)", "C=X groups: V$^X_{ee}$"),
):
    pps.style_axes(ax)
    for _, r in d.iterrows():
        ax.scatter(
            r.dG_exp,
            r[col],
            s=34,
            marker=ACCEPTOR_MARKER[r.acceptor],
            color=DONOR_COLOR[r.donor],
            edgecolor=pps.SURFACE,
            linewidth=0.6,
            zorder=3,
        )
        ax.annotate(
            str(r.number),
            (r.dG_exp, r[col]),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=pps.font_size(6.4),
            color=pps.INK_MUTED,
        )
    rho = spearmanr(d.dG_exp, d[col])[0]
    pps.stats_box(
        ax, [f"ρ {rho:+.2f}".replace("-", "−"), f"n = {len(d)}"], loc=STATS_LOC[col]
    )
    ax.set_xlabel("ΔG$_{exp}$ (trans − cis) [kcal/mol]")
    ax.set_ylabel(f"{label}, trans − cis [kcal/mol]")
    ax.invert_xaxis()  # stronger trans preference to the right
    pps.panel_title(ax, f"{letter}  {title}")
handles = [
    Line2D([], [], ls="none", marker="o", color=DONOR_COLOR[x], label=f"{x} donor")
    for x in ("O", "S")
] + [
    Line2D(
        [],
        [],
        ls="none",
        marker=ACCEPTOR_MARKER[a],
        color=pps.CONTEXT,
        label=f"{a} acceptor",
    )
    for a in ("ester", "amide", "thioamide")
]
axes[0].legend(
    handles=handles,
    loc="upper left",
    ncols=5,
    bbox_to_anchor=(-0.05, -0.3),
    handletextpad=0.2,
    columnspacing=1.2,
)

# ---- c: pair terms co-vary across molecules ----
ax = bottom[0]
pps.style_axes(ax)
pb = pd.read_csv(RESULTS / "03_model_compounds/pandey_trans_minus_cis.csv", index_col=0)
ome = m[(m.c_terminus == "OMe") & m.series.str.startswith("kubyshkin")]
covary = []
# series colours outside slots 0/1, which mean V_ee^X / V_cl in every other panel
for frame, label, color in (
    (pb, "4-X-prolines", pps.series_color(5)),
    (ome, "Ac-Xaa-OMe", pps.series_color(6)),
):
    rho = spearmanr(frame.v_cl, frame.v_xc)[0]
    ax.scatter(
        frame.v_cl,
        frame.v_xc,
        s=14,
        color=color,
        edgecolor=pps.SURFACE,
        linewidth=0.5,
        zorder=3,
        label=f"{label} (n = {len(frame)}, ρ = {rho:.2f})",
    )
    covary.append(frame.assign(series=label)[["series", "v_cl", "v_xc", "dG_exp"]])
ax.set_xlabel("ΔV$_{cl}$(O···C′), trans − cis [kcal/mol]")
ax.set_ylabel("ΔV$^X_{ee}$(O···C′), trans − cis [kcal/mol]")
ax.legend(loc="upper left", bbox_to_anchor=(-0.03, -0.24), handletextpad=0.2)
pps.panel_title(ax, "c  Contact atoms: terms co-vary")

# ---- d: pair terms vs experiment, per series ----
ax = bottom[1]
pps.style_axes(ax)
dep = pd.read_csv(RESULTS / "03_model_compounds/dependent_correlations.csv")
pair = dep[(dep.part == "A") & (dep.x1 == "v_xc") & (dep.x2 == "v_cl")].set_index(
    "series"
)
SERIES = [
    ("Phase 2 OMe esters (water)", "Ac-Xaa-OMe"),
    ("Phase 2 Newberry 1-6", "(thio)amides"),
    ("Phase 2 acid -> carboxylate (paired dd)", "COOH → COO$^-$"),
    ("Phase 2b Pandey all", "4-X-prolines"),
]
rows = pair.loc[[k for k, _ in SERIES]]
ypos = np.arange(len(rows))[::-1]
for yy, (key, r) in zip(ypos, rows.iterrows(), strict=True):
    ax.plot([r.rho2, r.rho1], [yy, yy], color=pps.GRID, lw=1.4, zorder=1)
    ax.text(
        -1.0,
        yy + 0.3,
        f"{dict(SERIES)[key]}  (n = {int(r.n)})",
        va="bottom",
        ha="left",
        color=pps.INK_MUTED,
        fontsize=pps.font_size(6.4),
    )
ax.scatter(
    rows.rho1,
    ypos,
    s=26,
    color=pps.series_color(0),
    edgecolor=pps.SURFACE,
    linewidth=0.6,
    zorder=3,
    label="V$^X_{ee}$",
)
ax.scatter(
    rows.rho2,
    ypos,
    s=26,
    color=pps.series_color(1),
    edgecolor=pps.SURFACE,
    linewidth=0.6,
    zorder=3,
    label="V$_{cl}$",
)
ax.vlines(
    np.zeros(len(ypos)), ypos - 0.18, ypos + 0.18, color=pps.INK_MUTED, lw=0.6, zorder=0
)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_ylim(-0.5, len(rows) - 0.2)
ax.set_xlim(-1, 1.05)
ax.set_xlabel("Spearman ρ with ΔG$_{exp}$")
pool = pair.loc["pooled"]
ax.legend(
    loc="upper left",
    bbox_to_anchor=(-0.03, -0.24),
    ncols=2,
    handletextpad=0.2,
    columnspacing=1.0,
)
ax.text(
    0.0,
    -0.42,
    f"pooled (n = {int(pool.n)}): Δρ = {pool.delta:+.2f}\n95 % CI "
    f"[{pool.ci_low:.2f}, {pool.ci_high:.2f}], p = {pool.p_boot:.2f}".replace("-", "−"),
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=pps.font_size(6.4),
)
pps.panel_title(ax, "d  Contact atoms vs experiment")
pd.concat(covary).to_csv(FIG + "source_data/si_pair_covariation.csv")
for suffix in ("pdf", "png"):
    fig.savefig(FIG + f"fig_si_thioamides.{suffix}", **pps.SAVEFIG)
d[
    [
        "name",
        "number",
        "donor",
        "acceptor",
        "K",
        "dG_exp",
        "v_cl",
        "v_xc",
        "group_v_cl",
        "group_v_xc",
        "q_x_trans",
        "d_trans",
    ]
].to_csv(FIG + "source_data/si_thioamides.csv")
print(d[["number", "K", "v_cl", "group_v_xc"]].sort_values("K").round(2).to_string())
