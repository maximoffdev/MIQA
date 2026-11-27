"""Within-series differences of MIQA and DFT-IQA pair terms (Table 1, Supplementary).

A series is one O...C' atom pair (atom indices) followed through all geometries of one
system: the conformers of one peptide sequence (5smallPeptides) or the separations of
one S66x8 dimer scan. Values are centred on their series mean; series with >= 2 points.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

COULOMB = 332.0637  # kcal/mol A per e^2


def series_name(file: str) -> str | None:
    m = re.match(r"\[5smallPeptides\]_\d+_([A-Z]+)\d+\.pkl", file)
    if m:
        return f"peptides:{m.group(1)}"
    m = re.match(r"\[S66x8\]_\d+_(.+?)(\d{3})\.pkl", file)
    return f"S66x8:{m.group(1)}" if m else None


def within_series(d: pd.DataFrame) -> pd.DataFrame:
    """Rows of ``d`` (combined_unconditioned.csv) in a series, with d_<term>_<dft|miqa>
    centred columns for v_cl, v_xc and the point-charge baseline pc_v_cl (MIQA charges)."""
    x = d.assign(series=d.file.map(series_name)).dropna(subset=["series"])
    x = x.assign(
        key=x.series + "|" + x.o.astype(str) + "|" + x.c.astype(str),
        source=x.series.str.split(":").str[0],
    )
    x = x[x.groupby("key").file.transform("nunique") >= 2].copy()
    x["pc_v_cl_miqa"] = COULOMB * x.q_o_miqa * x.q_c_miqa / x.d
    for col in ("v_cl_dft", "v_cl_miqa", "v_xc_dft", "v_xc_miqa", "pc_v_cl_miqa"):
        x[f"d_{col}"] = x[col] - x.groupby("key")[col].transform("mean")
    return x
