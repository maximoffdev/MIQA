"""Pandey 2013 4-substituted prolines (Ac-Xaa-OMe models): Boltzmann-averaged trans - cis
of the MIQA terms with K_trans/cis of Ac-TYXN-NH2 (run in the prep environment, python -I).
Input: $NPISTAR_WORK/phase2b/miqa_units, data/model_compounds/pandey_models.csv.
Output: results/03_model_compounds/pandey_trans_minus_cis.csv.
"""

from __future__ import annotations

import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import DATA, RESULTS, work

KT = 0.0019872 * 298.15
d = pd.concat(
    [
        pd.read_csv(f)
        for f in sorted(glob.glob(f"{work()}/phase2b/miqa_units/contacts_part*.csv"))
    ]
)
d["e"] = d.energy_ev * 23.060548
terms = [
    "e",
    "d",
    "theta",
    "e_inter",
    "v_cl",
    "v_xc",
    "group_e_inter",
    "group_v_cl",
    "group_v_xc",
    "q_acyl_x",
    "q_cterm_c",
]
rows = []
for (name, iso), g in d.groupby(["name", "isomer"]):
    w = np.exp(-(g.e - g.e.min()) / KT)
    w /= w.sum()
    r = {
        "name": name,
        "isomer": iso,
        "G": g.e.min() - KT * np.log(np.exp(-(g.e - g.e.min()) / KT).sum()),
        "exo_frac": float(w[g.pucker == "exo"].sum()),
    }
    r.update({t: float((w * g[t]).sum()) for t in terms if t != "e"})
    rows.append(r)
b = pd.DataFrame(rows)
t, c = b[b.isomer == "trans"].set_index("name"), b[b.isomer == "cis"].set_index("name")
diff = (t.drop(columns="isomer") - c.drop(columns="isomer")).dropna()
diff["exo_trans"] = t.exo_frac
m = pd.read_csv(DATA / "model_compounds/pandey_models.csv")
m.index = [re.sub(r"[^A-Za-z0-9_.+-]", "_", n) for n in m.name]
m["K"] = m.series.str.extract(r"K=([\d.]+)").astype(float)
diff = diff.join(m[["residue", "K"]], how="inner")
diff["dG_exp"] = -KT * np.log(diff.K)
cols = [
    "G",
    "v_xc",
    "v_cl",
    "e_inter",
    "group_v_xc",
    "group_v_cl",
    "group_e_inter",
    "d",
    "theta",
    "exo_trans",
]


def table(sub, label):
    print(f"\n{label}: n={len(sub)}")
    for col in cols:
        print(
            f"  {col:15s} spearman {spearmanr(sub.dG_exp, sub[col])[0]:+.2f}  pearson {pearsonr(sub.dG_exp, sub[col])[0]:+.2f}"
        )


table(diff, "all")
for s in ("4R", "4S"):
    table(diff[diff.residue.str.startswith(s)], s)
pd.set_option("display.width", 250)
print(
    diff.sort_values("dG_exp")[
        [
            "residue",
            "K",
            "dG_exp",
            "G",
            "v_xc",
            "v_cl",
            "group_v_xc",
            "group_v_cl",
            "d",
            "exo_trans",
        ]
    ]
    .round(2)
    .to_string()
)
diff.to_csv(RESULTS / "03_model_compounds/pandey_trans_minus_cis.csv")
