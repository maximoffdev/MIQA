"""Supplementary figure: within-series changes of V_cl and V_ee^X, MIQA vs DFT-IQA
(run in the prep environment, python -I).

Every point is one geometry of one series (validation_series.py), centred on the series
mean; colour = source (peptide conformers, S66x8 dimer scans). Statistics as in SI Table 1.
Writes figures/fig_si_series.{pdf,png} and figures/source_data/si_series.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import plot_style as pps
from common.paths import OUTPUT, RESULTS
from common.validation_series import within_series

FIG = f"{OUTPUT}/"
MM = 1 / 25.4
SOURCES = [("peptides", "peptides"), ("S66x8", "S66×8")]
COLORS = {"peptides": pps.series_color(3), "S66x8": pps.series_color(2)}

pps.apply(pps.PRINT_SCALE)
x = within_series(pd.read_csv(RESULTS / "01_validation/contacts_unconditioned.csv"))

fig, axes = plt.subplots(
    1, 2, figsize=(130 * MM, 64 * MM), gridspec_kw={"wspace": 0.42}
)
for ax, letter, term, symbol in (
    (axes[0], "a", "v_cl", "V$_{cl}$"),
    (axes[1], "b", "v_xc", "V$^X_{ee}$"),
):
    pps.style_axes(ax)
    true, pred = x[f"d_{term}_dft"], x[f"d_{term}_miqa"]
    lo, hi = float(min(true.min(), pred.min())), float(max(true.max(), pred.max()))
    pad = 0.05 * (hi - lo)
    lim = (lo - pad, hi + pad)
    ax.plot(lim, lim, color=pps.INK_MUTED, lw=1.0, ls="--", zorder=1)
    for source, label in SOURCES:
        s = x[x.source == source]
        ax.scatter(
            s[f"d_{term}_dft"],
            s[f"d_{term}_miqa"],
            s=12,
            color=COLORS[source],
            edgecolor=pps.SURFACE,
            linewidth=0.5,
            zorder=3,
            label=f"{label} ({s.key.nunique()} series)",
        )
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"Δ{symbol}, DFT-IQA [kcal/mol]")
    ax.set_ylabel(f"Δ{symbol}, MIQA [kcal/mol]")
    err = (pred - true).abs()
    per_series = err.groupby(x.key).mean()
    stats = [("MAE", err.mean()), ("MAE/series", per_series.median())]
    if term == "v_cl":
        stats.append(("q·q/R MAE", (x.d_pc_v_cl_miqa - true).abs().mean()))
    stats.append(("DFT SD", true.std()))
    lines = [f"{label:<11}{value:>6.2f}" for label, value in stats]
    pps.stats_box(ax, lines, loc="lower right" if term == "v_cl" else "upper left")
    if term == "v_xc":
        # zoom on the near-zero changes (most pairs are too far apart for V_ee^X to change)
        zoom = 0.15
        inset = ax.inset_axes([0.6, 0.14, 0.36, 0.34])
        pps.style_axes(inset)
        for source, _ in SOURCES:
            s = x[x.source == source]
            inset.scatter(
                s.d_v_xc_dft,
                s.d_v_xc_miqa,
                s=6,
                color=COLORS[source],
                edgecolor=pps.SURFACE,
                linewidth=0.3,
                zorder=3,
            )
        inset.plot(
            (-zoom, zoom), (-zoom, zoom), color=pps.INK_MUTED, lw=0.8, ls="--", zorder=1
        )
        inset.set_xlim(-zoom, zoom)
        inset.set_ylim(-zoom, zoom)
        inset.set_xticks([-0.1, 0.1])
        inset.set_yticks([-0.1, 0.1])
        inset.tick_params(labelsize=pps.font_size(5.6), length=1.8)
        print(
            f"inset (caption): |dV_ee^X| < {zoom} kcal/mol for {(true.abs() < zoom).mean():.0%} of points"
        )
    pps.panel_title(ax, f"{letter}  Δ{symbol} within series")
axes[0].legend(loc="upper left", handletextpad=0.2, borderaxespad=0.2)
for suffix in ("pdf", "png"):
    fig.savefig(FIG + f"fig_si_series.{suffix}", **pps.SAVEFIG)
x[
    [
        "series",
        "key",
        "file",
        "source",
        "d",
        "d_v_cl_dft",
        "d_v_cl_miqa",
        "d_pc_v_cl_miqa",
        "d_v_xc_dft",
        "d_v_xc_miqa",
    ]
].to_csv(FIG + "source_data/si_series.csv", index=False)
print(
    f"{len(x)} points, {x.key.nunique()} series; |dV_xc| < 0.1 kcal/mol for"
    f" {(x.d_v_xc_dft.abs() < 0.1).mean():.0%} of points"
)
