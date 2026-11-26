"""Table 1: MIQA vs DFT-IQA on carbonyl O...C' contacts (run in the prep environment, python -I).

Input: results/01_validation/contacts_unconditioned.csv (npistar_contact_validation.py
on the held-out test split and 5smallPeptides; energies in kcal/mol, MIQA with predicted
charges). Rows:
- through-space contacts: 2.7 <= d <= 3.3 A, >= 4 bonds apart or intermolecular;
- backbone-like 1,5 pairs: 4 bonds apart, 2.5 <= d < 3.6 A (the lower bound removes
  near-bonded O...C pairs in strained rings, d ~ 1.8 A, V_xc ~ -80 kcal/mol);
- differences within series: the same atom pair followed over the conformers of one
  peptide sequence (5smallPeptides) or the 8 points of one S66x8 dimer scan, each value
  relative to its series mean; series with >= 2 points. Reported as errors (pooled and
  per series) with a point-charge baseline for V_cl; a rank correlation is uninformative
  there, since V_cl follows 1/R and even fixed charges rank the changes at rho ~0.98.
Writes figures/output/tables/table1_validation.{csv,md}.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import OUTPUT, RESULTS
from common.validation_series import within_series

d = pd.read_csv(RESULTS / "01_validation/contacts_unconditioned.csv")
for term in ("e_inter", "v_cl", "v_xc"):
    d[f"{term}_err"] = d[f"{term}_miqa"] - d[f"{term}_dft"]


def absolute(label, s):
    return {
        "set": label,
        "n": len(s),
        "DFT V_ee^X median": s.v_xc_dft.median(),
        "V_ee^X MAE": s.v_xc_err.abs().mean(),
        "V_ee^X RMSE": np.sqrt((s.v_xc_err**2).mean()),
        "V_ee^X rho": spearmanr(s.v_xc_dft, s.v_xc_miqa)[0],
        "V_cl MAE": s.v_cl_err.abs().mean(),
        "E_inter MAE": s.e_inter_err.abs().mean(),
    }


rows = [
    absolute(
        "non-bonded contacts, 2.7-3.3 A, >= 4 bonds apart or intermolecular",
        d[d.d.between(2.7, 3.3) & ((d.bonds_apart >= 4) | (d.bonds_apart < 0))],
    ),
    absolute(
        "1,5 pairs (O=C-N-CA-C topology), 2.5-3.6 A",
        d[(d.bonds_apart == 4) & (d.d >= 2.5) & (d.d < 3.6)],
    ),
]


x = within_series(d)


def iqr(s):
    return f"{s.median():.2f} [{s.quantile(0.25):.2f}, {s.quantile(0.75):.2f}]"


# Delta rows: rank correlation is uninformative here (V_cl follows 1/R, so even fixed
# point charges rank the changes at rho ~0.98); report errors, pooled and per series
for term, baseline in (("v_cl", "pc_v_cl"), ("v_xc", None)):
    a = x[f"d_{term}_dft"]
    err = (x[f"d_{term}_miqa"] - a).abs()
    name = {"v_cl": "V_cl", "v_xc": "V_ee^X"}[term]
    row = {
        "set": f"Delta {name} within series ({x.key.nunique()} series, {len(x)} points)",
        "n": len(x),
        "DFT spread (SD)": a.std(),
        "DFT spread per series, median [IQR]": iqr(a.groupby(x.key).std()),
        "MAE": err.mean(),
        "MAE per series, median [IQR]": iqr(err.groupby(x.key).mean()),
    }
    if baseline:
        base = (x[f"d_{baseline}_miqa"] - a).abs()
        row["point-charge MAE"] = base.mean()
        row["point-charge MAE per series, median [IQR]"] = iqr(
            base.groupby(x.key).mean()
        )
    rows.append(row)
t = pd.DataFrame(rows)
t.to_csv(OUTPUT / "tables/table1_validation.csv", index=False)
with open(OUTPUT / "tables/table1_validation.md", "w") as handle:
    handle.write(
        "| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n"
    )
    for r in t.itertuples(index=False):
        handle.write(
            "| "
            + " | ".join(
                "" if pd.isna(v) else f"{v:.3g}" if isinstance(v, float) else str(v)
                for v in r
            )
            + " |\n"
        )
print(t.round(3).to_string(index=False))
