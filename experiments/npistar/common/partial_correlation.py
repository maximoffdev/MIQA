"""Partial rank correlation of MIQA terms with NBO E(2) at fixed contact geometry.

Each of E(2), -V_ee^X and -V_cl is regressed by ordinary least squares on the O...C'
distance d, d^2 and the angle theta = O...C'=O; the residuals are the parts that
geometry does not explain. The partial correlation is Spearman's rho between the E(2)
residuals and the residuals of a MIQA term.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import spearmanr

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class GeometryResiduals:
    e2: np.ndarray
    v_xc: np.ndarray  # residual of -V_ee^X
    v_cl: np.ndarray  # residual of -V_cl
    rho_v_xc: float
    rho_v_cl: float


def geometry_residuals(b: pd.DataFrame) -> GeometryResiduals:
    """``b``: Bartlett fragments with E_npi, vxc, vcl (kcal/mol), d_ours (A), theta (deg)."""
    design = np.column_stack([np.ones(len(b)), b.d_ours, b.d_ours**2, b.theta])

    def residual(values: np.ndarray) -> np.ndarray:
        return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]

    e2 = residual(b.E_npi.to_numpy())
    v_xc = residual(-b.vxc.to_numpy())
    v_cl = residual(-b.vcl.to_numpy())
    return GeometryResiduals(
        e2, v_xc, v_cl, spearmanr(e2, v_xc)[0], spearmanr(e2, v_cl)[0]
    )
