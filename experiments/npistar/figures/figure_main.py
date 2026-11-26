"""Main n->pi* figure (data panels b, c, e, f) and Table 2 (run in the prep environment, python -I).

Panels a and d are structures (figures/structures/, from export_structures.py), drawn
separately; here they are labelled placeholders. Inputs are analysis outputs, nothing is
recomputed except the bootstrap CI of panel f:
- b: results/02_nbo_calibration/nbo_vs_miqa_conditioned.csv (NBO E(2), M06-2X/
  jun-cc-pVDZ, of the Bartlett et al. 2013 fragments vs MIQA on the same 70 fragments)
- c, Table 2: results/dependent_correlations.csv (dependent_correlations.py)
- e, f: phase3/contacts_annotated.csv (phase3_proteins.py)

Style: paper_plot_style.py (print scale, 183 mm). V_xc = series slot 0, V_cl = slot 1,
controls in CONTEXT grey. Writes figures/fig_main.{pdf,png}, figures/source_data/panel_*.csv
and figures/table2_group_definitions.{csv,md}.

n->pi* geometry (Bartlett et al. 2010): d(O...C') <= 3.22 A and 99 <= angle(O...C'=O) <= 119 deg.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import plot_style as pps
from common.partial_correlation import geometry_residuals
from common.paths import OUTPUT, RESULTS

FIG = f"{OUTPUT}/"
SRC = FIG + "source_data/"
SEED = 20261123
N_BOOT = 2000
MM = 1 / 25.4
VXC, VCL = pps.series_color(0), pps.series_color(1)
VXC_BAR, VCL_BAR = pps.bar_color(0), pps.bar_color(1)
KCAL = "[kcal/mol]"

pps.apply(pps.PRINT_SCALE)


def minus(text):
    return text.replace("-", "−")


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


fig, axes = plt.subplots(
    2, 3, figsize=(183 * MM, 138 * MM), gridspec_kw={"hspace": 0.8, "wspace": 0.6}
)
(ax_a, ax_b, ax_c), (ax_d, ax_e, ax_f) = axes

# ---- a, d: structures (placeholders) ----
for ax, title, text in (
    (ax_a, "a  The O(i−1)···C′(i) contact", "trans vs cis\nAc-Pro-OMe"),
    (
        ax_d,
        "d  Contacts in crambin (1EJG)",
        "helices and sheet,\ncontacts coloured by −V$^{X}_{ee}$",
    ),
):
    ax.set_axis_off()
    ax.add_patch(
        FancyBboxPatch(
            (0.02, 0.02),
            0.96,
            0.96,
            boxstyle="round,pad=0.01",
            transform=ax.transAxes,
            fill=False,
            ls=(0, (3, 2)),
            lw=0.6,
            ec=pps.GRID,
        )
    )
    ax.text(
        0.5,
        0.5,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        color=pps.INK_MUTED,
    )
    pps.panel_title(ax, title)

# ---- b: MIQA V_xc vs NBO n->pi* (Bartlett 2013 fragments) ----
pps.style_axes(ax_b)
b = pd.read_csv(RESULTS / "02_nbo_calibration/nbo_vs_miqa_conditioned.csv")
x, y = -b.vxc.to_numpy(), b.E_npi.to_numpy()
slope, intercept = np.polyfit(x, y, 1)
dep = pd.read_csv(RESULTS / "03_model_compounds/dependent_correlations.csv")
bart = dep[(dep.part == "bartlett") & dep.series.str.startswith("conditioned")].iloc[0]
ax_b.scatter(x, y, s=14, color=VXC, edgecolor=pps.SURFACE, linewidth=0.6, zorder=3)
grid = np.linspace(x.min(), x.max(), 50)
ax_b.plot(grid, slope * grid + intercept, color=pps.INK, lw=1.2, zorder=4)
ax_b.set_xlabel(f"−V$^{{X}}_{{ee}}$(O···C′), MIQA {KCAL}")
ax_b.set_ylabel(f"n→π* E$^{{(2)}}$, NBO {KCAL}")
res = geometry_residuals(b)  # partial correlations at fixed geometry (Supplementary)
partial_x, partial_cl = res.rho_v_xc, res.rho_v_cl
pps.stats_box(
    ax_b,
    [
        "   ρ   partial",
        minus(f"{bart.rho1:.2f}    {partial_x:+.2f}  V$^X_{{ee}}$"),
        minus(f"{bart.rho2:.2f}    {partial_cl:+.2f}  V$_{{cl}}$"),
        f"n = {len(x)}",
    ],
)
ax_b.set_ylim(top=3.7)  # headroom for the statistics
pps.panel_title(ax_b, "b  V$^{X}_{ee}$ vs NBO n→π*")
print(
    f"panel b partial rho (d, d^2, theta): V_ee^X {partial_x:+.3f}, V_cl {partial_cl:+.3f}"
)
print(
    f"panel b fit (caption): E2 = {slope:.2f} (-V_ee^X) {intercept:+.2f}, n = {len(x)};"
    f" delta rho 95% CI [{bart.ci_low:.2f}, {bart.ci_high:.2f}], p_boot {bart.p_boot:.4f}"
)
pd.DataFrame(
    {
        "structure": b.key,
        "minus_v_xc_kcal": x,
        "nbo_e2_kcal": y,
        "minus_v_cl_kcal": -b.vcl,
    }
).to_csv(SRC + "panel_b.csv", index=False)

# ---- c: which C=O...C=O term follows the measured trans/cis preference ----
pps.style_axes(ax_c)
SERIES = [
    ("Phase 2 OMe esters (water)", "Ac-Xaa-OMe"),
    ("Phase 2 Newberry 1-6", "(thio)amides"),
    ("Phase 2 acid -> carboxylate (paired dd)", "COO$^-$ − COOH"),
    ("Phase 2b Pandey all", "4-X-prolines"),
]
c = dep[
    (dep.part == "A") & (dep.x1 == "group_v_xc") & (dep.x2 == "group_v_cl")
].set_index("series")
rows = c.loc[[s for s, _ in SERIES]]
ypos = np.arange(len(rows))[::-1]
for yy, (key, r) in zip(ypos, rows.iterrows(), strict=True):
    ax_c.plot([r.rho2, r.rho1], [yy, yy], color=pps.GRID, lw=1.4, zorder=1)
    ax_c.text(
        1.1, yy, stars(r.p_boot), va="center", ha="left", fontsize=pps.font_size(6.4)
    )
    ax_c.text(
        -1.0,
        yy + 0.3,
        f"{dict(SERIES)[key]}  (n = {int(r.n)})",
        va="bottom",
        ha="left",
        color=pps.INK_MUTED,
        fontsize=pps.font_size(6.4),
        bbox={"facecolor": pps.SURFACE, "edgecolor": "none", "pad": 0.5},
    )
ax_c.scatter(
    rows.rho1,
    ypos,
    s=26,
    color=VXC,
    edgecolor=pps.SURFACE,
    linewidth=0.6,
    zorder=3,
    label="V$^{X}_{ee}$",
)
ax_c.scatter(
    rows.rho2,
    ypos,
    s=26,
    color=VCL,
    edgecolor=pps.SURFACE,
    linewidth=0.6,
    zorder=3,
    label="V$_{cl}$",
)
ax_c.vlines(
    np.zeros(len(ypos)), ypos - 0.18, ypos + 0.18, color=pps.INK_MUTED, lw=0.6, zorder=0
)
ax_c.set_yticks([])
ax_c.spines["left"].set_visible(False)
ax_c.set_ylim(-0.5, len(rows) - 0.2)
ax_c.set_xlim(-1, 1.05)
ax_c.set_xlabel("Spearman ρ with ΔG$_{exp}$")
pool = dep[
    (dep.part == "A")
    & (dep.series == "pooled")
    & (dep.x1 == "group_v_xc")
    & (dep.x2 == "group_v_cl")
].iloc[0]
ax_c.legend(
    loc="upper left",
    bbox_to_anchor=(-0.03, -0.24),
    ncols=2,
    handletextpad=0.2,
    columnspacing=1.0,
)
p_text = "p < 0.001" if pool.p_boot < 0.001 else f"p = {pool.p_boot:.3f}"
ax_c.text(
    0.0,
    -0.40,
    minus(
        f"pooled (n = {int(pool.n)}): Δρ = {pool.delta:+.2f}\n"
        f"95 % CI [{pool.ci_low:.2f}, {pool.ci_high:.2f}], {p_text}"
    ),
    transform=ax_c.transAxes,
    ha="left",
    va="top",
    fontsize=pps.font_size(6.4),
)
pps.panel_title(ax_c, "c  Trans/cis preference")
rows.assign(label=[label for _, label in SERIES]).to_csv(SRC + "panel_c.csv")

# ---- e, f: proteins ----
d = pd.read_csv(
    RESULTS / "05_proteins/residue_contacts.csv.gz",
    keep_default_na=False,
    low_memory=False,
)
for col in d.columns:
    if col.startswith(("group_", "amide_", "plane_")) and d[col].dtype == object:
        d[col] = d[col].replace("", np.nan).astype(float)
for col in ("cis", "window"):
    d[col] = d[col].astype(str) == "True"

pps.style_axes(ax_e)
CLASSES = [
    ("alpha", "α-helix"),
    ("3_10", "3$_{10}$-helix"),
    ("PPII", "PPII"),
    ("turn", "turn"),
    ("coil", "coil"),
    ("beta", "β-strand"),
]
trans = d[~d.cis]
med = [(-trans[trans.ss == k].v_xc).median() for k, _ in CLASSES]
share = [trans[trans.ss == k].window.mean() for k, _ in CLASSES]
cis_med = (-d[d.cis].v_xc).median()
names = [name for _, name in CLASSES] + ["cis peptides"]
values = med + [cis_med]
ys = np.arange(len(names))[::-1]
for yy, v, is_cis in zip(ys, values, [False] * len(CLASSES) + [True], strict=True):
    ax_e.barh(yy, v, height=0.68, **pps.bar_style(pps.CONTEXT if is_cis else VXC_BAR))
ax_e.axvline(cis_med, color=pps.INK_MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)
for yy, v, s in zip(ys[: len(med)], med, share, strict=True):
    ax_e.text(
        v + 0.08,
        yy,
        f"{s:.0%}",
        va="center",
        ha="left",
        color=pps.INK_MUTED,
        fontsize=pps.font_size(6.4),
    )
ax_e.text(
    max(med) + 0.08,
    ys[0] + 0.75,
    "in n→π* geometry",
    va="bottom",
    ha="left",
    color=pps.INK_MUTED,
    fontsize=pps.font_size(6.4),
)
ax_e.set_yticks(ys, names)
ax_e.tick_params(axis="y", length=0)
ax_e.spines["left"].set_visible(False)
ax_e.set_xlim(0, max(values) * 1.5)
ax_e.set_ylim(-0.6, len(names) - 0.1)
ax_e.set_xlabel(f"−V$^{{X}}_{{ee}}$(O···C′), median {KCAL}")
pps.panel_title(ax_e, f"e  {d.entry.nunique()} proteins")
pd.DataFrame(
    {
        "class": [n for n, _ in CLASSES] + ["cis"],
        "n": [int((trans.ss == k).sum()) for k, _ in CLASSES] + [int(d.cis.sum())],
        "median_minus_v_xc": values,
        "share_in_npistar_geometry": share + [np.nan],
    }
).to_csv(SRC + "panel_e.csv", index=False)
print(f"panel e: {len(d)} residues, {int(d.cis.sum())} cis")

# broken y-axis: the O...C' pair V_cl change (~ -50) is an order of magnitude larger
spec = ax_f.get_subplotspec().subgridspec(2, 1, height_ratios=[3.2, 1], hspace=0.12)
ax_f.remove()
ax_f = fig.add_subplot(spec[0])
ax_f_low = fig.add_subplot(spec[1], sharex=ax_f)
for ax in (ax_f, ax_f_low):
    pps.style_axes(ax)
DEFS = [("pair", "O···C′"), ("group", "C=O"), ("amide", "amide"), ("plane", "plane")]
COLUMNS = {"pair": {"v_xc": "v_xc", "v_cl": "v_cl"}}
rng = np.random.default_rng(SEED)
w_rows, c_rows = (
    d[d.window].dropna(subset=["plane_v_cl"]),
    d[d.cis].dropna(subset=["plane_v_cl"]),
)
f_rows = []
for u, name in DEFS:
    for term in ("v_xc", "v_cl"):
        col = COLUMNS.get(u, {}).get(term, f"{u}_{term}")
        a, bb = w_rows[col].to_numpy(), c_rows[col].to_numpy()
        boot = [
            np.median(rng.choice(a, len(a))) - np.median(rng.choice(bb, len(bb)))
            for _ in range(N_BOOT)
        ]
        charge = "atoms" if u == "pair" else f"{w_rows[f'{u}_q_donor'].median():+.2f} e"
        f_rows.append(
            {
                "definition": name.replace("\n", " "),
                "term": term,
                "delta_median": np.median(a) - np.median(bb),
                "ci_low": np.percentile(boot, 2.5),
                "ci_high": np.percentile(boot, 97.5),
                "net_charge": charge,
                "n_contact": len(a),
                "n_cis": len(bb),
            }
        )
f = pd.DataFrame(f_rows)
xs = np.arange(len(DEFS))
for off, term, color, label in (
    (-0.19, "v_xc", VXC_BAR, "V$^{X}_{ee}$"),
    (0.19, "v_cl", VCL_BAR, "V$_{cl}$"),
):
    s = f[f.term == term]
    for ax in (ax_f, ax_f_low):
        ax.bar(
            xs + off,
            s.delta_median,
            width=0.36,
            label=label if ax is ax_f else None,
            **pps.bar_style(color),
        )
        ax.errorbar(
            xs + off,
            s.delta_median,
            yerr=[s.delta_median - s.ci_low, s.ci_high - s.delta_median],
            fmt="none",
            ecolor=pps.INK,
            elinewidth=0.6,
            capsize=1.5,
            capthick=0.6,
        )
pair_cl = f[(f.term == "v_cl") & (f.definition.str.startswith("O"))].iloc[0]
ax_f_low.text(
    0.19,
    pair_cl.ci_low - 1.0,
    minus(f"{pair_cl.delta_median:.0f}"),
    ha="center",
    va="top",
    fontsize=pps.font_size(6.4),
    color=pps.INK,
)
ax_f.set_ylim(-8, 8)
ax_f_low.set_ylim(-64, -44)
ax_f_low.set_yticks([-60, -50])
ax_f.axhline(0, color=pps.INK, lw=0.7)
ax_f.spines["bottom"].set_visible(False)
ax_f.tick_params(axis="x", bottom=False, labelbottom=False)
# break marks on the left spine
kw = {
    "marker": [(-1, -0.5), (1, 0.5)],
    "markersize": 5,
    "linestyle": "none",
    "color": pps.INK,
    "mec": pps.INK,
    "mew": 0.7,
    "clip_on": False,
}
ax_f.plot([0], [0], transform=ax_f.transAxes, **kw)
ax_f_low.plot([0], [1], transform=ax_f_low.transAxes, **kw)
labels = []
for (_, name), charge in zip(DEFS, f[f.term == "v_xc"].net_charge, strict=True):
    labels.append(f"{name}\n{minus(charge)}")
ax_f_low.set_xticks(xs, labels)
ax_f_low.tick_params(axis="x", length=0, labelsize=pps.font_size(6.4))
ax_f.set_ylabel(f"Δ(contact − cis) {KCAL}")
ax_f.yaxis.set_label_coords(-0.2, 0.3)
ax_f.legend(loc="upper right", handletextpad=0.3)
pps.panel_title(ax_f, "f  Fragment definition")
f.to_csv(SRC + "panel_f.csv", index=False)

for suffix in ("pdf", "png"):
    fig.savefig(FIG + f"fig_main.{suffix}", **pps.SAVEFIG)

# ---- Table 2: fragment definitions, pooled delta rho ----
# one row per fragment level (V_ee^X vs V_cl of the same fragments, gas-phase model
# compounds); net charges: QTAIM medians over all minima of the neutral compounds
charges = pd.read_csv(RESULTS / "03_model_compounds/fragment_charges.csv").set_index(
    "fragment"
)
# C=O groups from part A, the same test as panel c
LEVELS = [  # (dependent_correlations part, x1, x2, fragment, fragment_charges row)
    ("A", "v_xc", "v_cl", "contact atoms O(i−1)···C′(i)", "atoms"),
    ("A", "group_v_xc", "group_v_cl", "C=O groups", "group"),
    ("B", "amide_v_xc", "amide_v_cl", "amide units (O=C–N–H)", "amide"),
    ("B", "plane_v_xc", "plane_v_cl", "peptide planes", "plane"),
]
rows = []
for part, x1, x2, name, fragment in LEVELS:
    sel = dep[
        (dep.part == part)
        & (dep.x1 == x1)
        & (dep.x2 == x2)
        & ~dep.series.str.startswith("Phase 2c")
    ]
    pool, series = sel[sel.series == "pooled"].iloc[0], sel[sel.series != "pooled"]
    rows.append(
        {
            "fragment": name,
            "net charge, donor / acceptor [e]": minus(
                f"{charges.loc[fragment, 'q_donor']:+.2f} / {charges.loc[fragment, 'q_acceptor']:+.2f}"
            ),
            "pooled Δρ [95 % CI]": minus(
                f"{pool.delta:+.2f} [{pool.ci_low:+.2f}, {pool.ci_high:+.2f}]"
            ),
            "p": "< 0.001" if pool.p_boot < 0.001 else f"{pool.p_boot:.2f}",
            "series with p < 0.05": f"{(series.p_boot < 0.05).sum()} of {len(series)}",
        }
    )
t2 = pd.DataFrame(rows)
t2.to_csv(FIG + "tables/table2_group_definitions.csv", index=False)
with open(FIG + "tables/table2_group_definitions.md", "w") as handle:
    handle.write(
        "| " + " | ".join(t2.columns) + " |\n|" + "---|" * len(t2.columns) + "\n"
    )
    for r in t2.itertuples(index=False):
        handle.write("| " + " | ".join(str(v) for v in r) + " |\n")
print(t2.to_string(index=False))
print(f"wrote {FIG}fig_main.pdf/.png, source data and Table 2")
