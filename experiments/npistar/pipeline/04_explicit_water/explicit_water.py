"""Explicit-water check of the model-compound results (run in the prep environment, python -I).

Inputs: $NPISTAR_WORK/phase2_solv/miqa/{gas,solvated,stripped}_part*.csv
(npistar_minima_contacts on the minima and the UMA MD droplets) and the trans - cis tables
of results/03_model_compounds. Output: results/04_explicit_water/trans_minus_cis_solvated.csv.

Per molecule and (isomer, pucker) state, three values of each MIQA contact term:
gas = the lowest gas-phase minimum (the MD start), solv = mean over the droplet
snapshots, strip = mean over the same snapshots without water. All with the
unconditioned charge model. States are combined with the same gas-phase UMA
Boltzmann weights per isomer (MD gives no state free energies), then trans - cis.
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import RESULTS, work

P = f"{work()}/"
KT = 0.0019872 * 298.15
KCAL = 23.060548
TERMS = ["d", "v_xc", "v_cl", "group_v_xc", "group_v_cl", "group_e_inter"]


def load(pattern):
    return pd.concat(
        [pd.read_csv(f) for f in sorted(glob.glob(P + pattern))], ignore_index=True
    )


gas = load("phase2_solv/miqa/gas_part*.csv")
gas["E"] = gas.energy_ev * KCAL
solv = load("phase2_solv/miqa/solvated_part*.csv")
strip = load("phase2_solv/miqa/stripped_part*.csv")
for snap in (solv, strip):
    snap["state_isomer"], snap["state_pucker"] = snap.start_isomer, snap.start_pucker

# gas-phase state weights within each isomer
g_state = gas.groupby(["name", "isomer", "pucker"]).E.apply(
    lambda e: e.min() - KT * np.log(np.exp(-(e - e.min()) / KT).sum())
)
w = g_state.groupby(level=["name", "isomer"]).transform(
    lambda g: np.exp(-(g - g.min()) / KT) / np.exp(-(g - g.min()) / KT).sum()
)
lowest = gas.loc[gas.groupby(["name", "isomer", "pucker"]).E.idxmin()].set_index(
    ["name", "isomer", "pucker"]
)
per_state = {
    "gas": lowest[TERMS],
    "solv": solv.groupby(["name", "state_isomer", "state_pucker"])[
        TERMS + ["solvent_v_xc_acyl_x", "solvent_v_xc_cterm_x"]
    ].mean(),
    "strip": strip.groupby(["name", "state_isomer", "state_pucker"])[TERMS].mean(),
}
for k in ("solv", "strip"):
    per_state[k].index.names = ["name", "isomer", "pucker"]
complete = set(per_state["solv"].index)
states = pd.Series(list(w.index), index=w.index.get_level_values("name"))
done = {n for n, keys in states.groupby(level=0) if set(keys) <= complete}
print(
    f"molecules with every state simulated: {len(done)} of {w.index.get_level_values(0).nunique()}"
)

flips = solv[solv.isomer != solv.start_isomer]
print(
    f"snapshots: {len(solv)}; amide isomer changed in {len(flips)};"
    f" pucker differs from start in {(solv.pucker != solv.start_pucker).mean():.0%}"
)


def delta(table):
    t = table.join(w.rename("w"), how="inner")
    t = t[t.index.get_level_values("name").isin(done)]
    avg = (
        t[[c for c in t.columns if c != "w"]]
        .mul(t.w, axis=0)
        .groupby(level=["name", "isomer"])
        .sum()
    )
    return avg.xs("trans", level="isomer") - avg.xs("cis", level="isomer"), avg


D = {}
for k, table in per_state.items():
    D[k], avg = delta(table)
    if k == "solv":
        trans_avg = avg.xs("trans", level="isomer")

# experimental K per molecule key
p2 = pd.read_csv(
    RESULTS / "03_model_compounds/trans_minus_cis_with_exp.csv", index_col=0
)
pb = pd.read_csv(RESULTS / "03_model_compounds/pandey_trans_minus_cis.csv", index_col=0)
exp = pd.concat(
    [
        p2[["residue", "c_terminus", "series", "K"]],
        pb[["residue", "K"]].assign(c_terminus="OMe", series="pandey2013"),
    ]
)
exp["dG_exp"] = -KT * np.log(exp.K)


def rho(sub, col):
    return spearmanr(sub.dG_exp, sub[col])[0]


def table(label, keys, dg=None):
    rows = []
    for variant in ("gas", "strip", "solv"):
        s = D[variant].join(exp, how="inner").loc[lambda x: x.index.isin(keys)]
        if dg is not None:
            s = s.assign(dG_exp=dg.reindex(s.index))
        s = s.dropna(subset=["dG_exp"])
        rows.append(
            {
                "variant": variant,
                "n": len(s),
                **{
                    c: round(rho(s, c), 2)
                    for c in ("v_xc", "v_cl", "group_v_xc", "group_v_cl")
                },
            }
        )
    print(f"\n{label}\n" + pd.DataFrame(rows).to_string(index=False))


ome = exp[(exp.c_terminus == "OMe") & exp.series.str.startswith("kubyshkin")].index
table("Ac-Xaa-OMe in water (Kubyshkin/Kotch)", ome)
nw = list(exp[exp.series.str.startswith("newberry", na=False)].index) + ["Ac-Pro-OMe"]
dg_nw = exp.dG_exp.copy()
dg_nw["Ac-Pro-OMe"] = -KT * np.log(4.6)
table("Newberry 1-6 (K in D2O)", nw, dg_nw)
pandey = exp[exp.series == "pandey2013"]
table("Pandey all", pandey.index)
table("Pandey 4R", pandey[pandey.residue.str.startswith("4R")].index)
table("Pandey 4S", pandey[pandey.residue.str.startswith("4S")].index)

# acid -> carboxylate, paired per residue
acid = exp[exp.c_terminus == "OH"]
salt = exp[exp.c_terminus == "O(-)"]
print("\nacid -> carboxylate, paired (Spearman of ΔΔG_exp vs ΔΔ term)")
for variant in ("gas", "strip", "solv"):
    a = D[variant].reindex(acid.index).set_index(acid.residue)
    s = D[variant].reindex(salt.index).set_index(salt.residue)
    ddg = salt.set_index("residue").dG_exp - acid.set_index("residue").dG_exp
    dd = (s - a).join(ddg.rename("dG_exp")).dropna()
    print(
        f"  {variant:5s} n={len(dd)} "
        + " ".join(
            f"{c} {rho(dd, c):+.2f}"
            for c in ("v_xc", "v_cl", "group_v_xc", "group_v_cl")
        )
        + f" | mean ΔΔgroup_v_xc {dd.group_v_xc.mean():+.2f}"
    )

# what water does to the trans-state contact itself
both = D["gas"].join(D["solv"], how="inner", lsuffix="_gas", rsuffix="_solv")
print("\nmean trans - cis, gas vs water:")
for c in TERMS:
    print(
        f"  {c:14s} gas {both[c + '_gas'].mean():+7.2f}  water {both[c + '_solv'].mean():+7.2f}"
    )
print(
    f"water H-bond V_xc in trans (mean): acyl O {trans_avg.solvent_v_xc_acyl_x.mean():+.2f}, C-terminal X {trans_avg.solvent_v_xc_cterm_x.mean():+.2f} kcal/mol"
)
D["solv"].join(D["gas"], rsuffix="_gas").join(exp).to_csv(
    RESULTS / "04_explicit_water/trans_minus_cis_solvated.csv"
)
