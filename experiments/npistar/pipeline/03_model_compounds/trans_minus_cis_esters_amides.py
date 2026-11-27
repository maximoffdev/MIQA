"""Kubyshkin/Kotch esters, Newberry 1-6, acids and carboxylates: Boltzmann-averaged
trans - cis of the MIQA terms with the measured K_trans/cis (run in the prep environment, python -I). Input: $NPISTAR_WORK/phase2/miqa_units (npistar_minima_contacts),
data/model_compounds/{molecules,k_trans_cis}.csv. Output:
results/03_model_compounds/trans_minus_cis_with_exp.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import glob

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from common.paths import DATA, RESULTS, work

d = pd.concat(
    [
        pd.read_csv(f)
        for f in sorted(glob.glob(f"{work()}/phase2/miqa_units/contacts_part*.csv"))
    ]
)
kT = 0.593
K = 23.060548
d["E"] = d.energy_ev * K
cols = [
    "d",
    "theta",
    "v_xc",
    "v_cl",
    "e_inter",
    "group_v_xc",
    "group_v_cl",
    "group_e_inter",
    "q_acyl_x",
    "q_cterm_c",
]


def boltz(g):
    w = np.exp(-(g.E - g.E.min()) / kT)
    s = pd.Series({c: (g[c] * w).sum() / w.sum() for c in cols})
    s["G"] = g.E.min() - kT * np.log(w.sum())
    return s


# one row per molecule, (term, isomer) columns
b = d.groupby(["name", "isomer"]).apply(boltz, include_groups=False).unstack("isomer")  # noqa: PD010
D = pd.DataFrame(
    {
        c: b[(c, "trans")] - b[(c, "cis")]
        for c in [
            "G",
            "v_xc",
            "v_cl",
            "e_inter",
            "group_v_xc",
            "group_v_cl",
            "group_e_inter",
        ]
    }
)
D["d_trans"] = b[("d", "trans")]
D["q_c_trans"] = b[("q_cterm_c", "trans")]
D["q_x_trans"] = b[("q_acyl_x", "trans")]
mol = pd.read_csv(DATA / "model_compounds/molecules.csv")
mol["key"] = mol.name.str.replace(r"[^A-Za-z0-9_.+-]", "_", regex=True)
k = pd.read_csv(DATA / "model_compounds/k_trans_cis.csv")
k = k[k.solvent != "dioxane"]
kmap = {(r.residue, r.c_terminus): r.K_trans_cis for r in k.itertuples()}
ct = {"OMe": "methyl ester", "OH": "acid", "O(-)": "carboxylate"}
mol["K"] = [
    kmap.get((r.residue, ct.get(r.c_terminus, "")), np.nan) for r in mol.itertuples()
]
for n, v in {
    "thioAc-Pro-OMe": 7.8,
    "Ac-Pro-NMe2": 3.4,
    "thioAc-Pro-NMe2": 4.1,
    "Ac-Pro-C(S)NMe2": 2.2,
    "thioAc-Pro-C(S)NMe2": 6.3,
}.items():
    mol.loc[mol.name == n, "K"] = v
m = mol.set_index("key").join(D, how="inner")
m["dG_exp"] = -kT * np.log(m.K)
m.to_csv(RESULTS / "03_model_compounds/trans_minus_cis_with_exp.csv")


def report(name, s, cs=("G", "v_xc", "v_cl", "group_v_xc", "group_v_cl")):
    s = s.dropna(subset=["dG_exp"])
    print(f"\n== {name} (n={len(s)})")
    for c in cs:
        print(
            f"  ΔG_exp vs Δ{c:11s} spearman {spearmanr(s.dG_exp, s[c])[0]:+.2f}  pearson {pearsonr(s.dG_exp, s[c])[0]:+.2f}"
        )


nw = m[m.series.str.startswith("newberry")].copy()
p1 = m.loc[["Ac-Pro-OMe"]].copy()
p1["K"] = 4.6
p1["dG_exp"] = -kT * np.log(4.6)
nw = pd.concat([p1, nw])
report("Newberry 1-6, UMA geometries (K in D2O)", nw)
print(
    nw[["K", "v_xc", "v_cl", "group_v_xc", "group_v_cl", "q_x_trans", "q_c_trans"]]
    .round(2)
    .sort_values("K")
    .to_string()
)
# paired acid -> carboxylate
a = m[m.c_terminus == "OH"].set_index("residue")
s = m[m.c_terminus == "O(-)"].set_index("residue")
pr = pd.DataFrame({"K_acid": a.K, "K_salt": s.K})
for c in ["dG_exp", "G", "v_xc", "v_cl", "group_v_xc", "group_v_cl", "q_c_trans"]:
    pr["dd_" + c] = s[c] - a[c]
print("\n== acid -> carboxylate (same residue): ΔΔ = Δ(salt) - Δ(acid)")
print(pr.round(2).sort_values("dd_dG_exp").to_string())
for c in ["G", "v_xc", "v_cl", "group_v_xc", "group_v_cl"]:
    print(
        f"  ΔΔG_exp vs ΔΔ{c:11s} spearman {spearmanr(pr.dd_dG_exp, pr['dd_' + c])[0]:+.2f}  pearson {pearsonr(pr.dd_dG_exp, pr['dd_' + c])[0]:+.2f}"
    )
print(
    f"  mean ΔΔG_exp {pr.dd_dG_exp.mean():+.2f}; mean ΔΔV_xc {pr.dd_v_xc.mean():+.2f}; mean ΔΔV_cl {pr.dd_v_cl.mean():+.2f}; mean ΔΔgroupV_xc {pr.dd_group_v_xc.mean():+.2f}; mean ΔΔgroupV_cl {pr.dd_group_v_cl.mean():+.2f}"
)
