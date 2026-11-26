"""Supplementary figure: V_ee^X and V_cl vs NBO E(2) at fixed contact geometry
(run in the prep environment, python -I).

Residuals of E(2), -V_ee^X and -V_cl after linear regression on d, d^2 and theta
(partial_correlation.py), for the 70 Bartlett 2013 fragments of Fig. 8b. Writes
figures/fig_si_partial.{pdf,png} and figures/source_data/si_partial.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import plot_style as pps
from common.partial_correlation import geometry_residuals
from common.paths import OUTPUT, RESULTS

FIG = f"{OUTPUT}/"
MM = 1 / 25.4

pps.apply(pps.PRINT_SCALE)
b = pd.read_csv(RESULTS / "02_nbo_calibration/nbo_vs_miqa_conditioned.csv")
res = geometry_residuals(b)

fig, axes = plt.subplots(
    1, 2, figsize=(120 * MM, 56 * MM), gridspec_kw={"wspace": 0.45}
)
# stats boxes in the empty corners
for ax, letter, term, values, rho, color, box in (
    (
        axes[0],
        "a",
        "V$^X_{ee}$",
        res.v_xc,
        res.rho_v_xc,
        pps.series_color(0),
        "lower right",
    ),
    (
        axes[1],
        "b",
        "V$_{cl}$",
        res.v_cl,
        res.rho_v_cl,
        pps.series_color(1),
        "upper right",
    ),
):
    pps.style_axes(ax)
    ax.axhline(0, color=pps.GRID, lw=0.7, zorder=0)
    ax.axvline(0, color=pps.GRID, lw=0.7, zorder=0)
    ax.scatter(
        values,
        res.e2,
        s=14,
        color=color,
        edgecolor=pps.SURFACE,
        linewidth=0.6,
        zorder=3,
    )
    ax.set_xlabel(f"residual of −{term} [kcal/mol]")
    ax.set_ylabel("residual of E$^{(2)}$ [kcal/mol]")
    pps.stats_box(
        ax, [f"partial ρ {rho:+.2f}".replace("-", "−"), f"n = {len(values)}"], loc=box
    )
    pps.panel_title(ax, f"{letter}  {term} at fixed geometry")
for suffix in ("pdf", "png"):
    fig.savefig(FIG + f"fig_si_partial.{suffix}", **pps.SAVEFIG)
pd.DataFrame(
    {
        "structure": b.key,
        "residual_e2": res.e2,
        "residual_minus_v_ee_x": res.v_xc,
        "residual_minus_v_cl": res.v_cl,
    }
).to_csv(FIG + "source_data/si_partial.csv", index=False)
print(
    f"partial rho: V_ee^X {res.rho_v_xc:+.3f}, V_cl {res.rho_v_cl:+.3f}; residual SD"
    f" E2 {np.std(res.e2):.2f}, V_ee^X {np.std(res.v_xc):.2f}, V_cl {np.std(res.v_cl):.2f}"
)
