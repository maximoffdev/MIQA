"""Collagen triple helices and fluoroprolines (run in the prep environment, python -I).

Inputs (MIQA per residue from npistar_protein_contacts.py, row i = O(i-1)...C'(i)),
all under $NPISTAR_WORK:
- phase4/crystal_contacts/: 11 collagen crystal structures and thioredoxin
  Pro76 / (4R)-FPro76 / (4S)-FPro76 (4HU7, 4HUA, 4HU9).
- phase4/variant_contacts/ + phase4/variants/*.json: (Xaa-Yaa-Gly)9 variants built on
  the 3B0S POG helix and relaxed with UMA, one run per (Xaa, Yaa) pucker combination.

Roles from the Gly register: row X = O(Gly)...C'(Xaa), row Y = O(Xaa)...C'(Yaa) (the
contact the Yaa Cg-exo pucker is said to strengthen), row G = O(Yaa)...C'(Gly). The
interstrand H-bond Gly N-H...O=C(Xaa) is the hbond_v_xc_o of the X rows. Rows within
3 residues of a chain end are excluded.

T_m: data/collagen/tm_shoulders_raines_2009.csv (Shoulders & Raines, Annu Rev Biochem
2009, Table 2, (XaaYaaGly)10; ranges at their midpoint); "no helix" ranks below every T_m. (Pro-flp-Gly) is reported only for
n = 7 (no helix).

Preorganization (section 7): pucker populations of the free residues from the UMA
minima of the trans Ac-Xaa-OMe models (Phase 2, Pandey 4S-chloro, phase4/monomers
for 4R-Clp), Boltzmann at 298 K; penalty per triplet = -RT ln[p_endo(Xaa) p_exo(Yaa)],
the helix needing Xaa endo and Yaa exo.

Output: results/06_collagen/variants_summary.csv.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import DATA, RESULTS, work

P = f"{work()}/phase4/"
KCAL = 23.060548
TERMS = ["d", "theta", "v_xc", "v_cl", "group_v_xc", "group_v_cl"]
NO_HELIX = -np.inf
_tm = pd.read_csv(DATA / "collagen/tm_shoulders_raines_2009.csv")
TM = {r.variant: (r.tm_c if r.helix else NO_HELIX) for r in _tm.itertuples()}
END_MARGIN = 3
KT = 0.0019872 * 298.15
N = f"{work()}/"
MONOMERS = {
    "P": "phase2/minima/Ac-Pro-OMe.csv",
    "O": "phase2/minima/Ac-_4R_-Hyp-OMe.csv",
    "o": "phase2/minima/Ac-_4S_-hyp-OMe.csv",
    "F": "phase2/minima/Ac-_4R_-Flp-OMe.csv",
    "f": "phase2/minima/Ac-_4S_-flp-OMe.csv",
    "c": "phase2b/minima/pandey_4S-chloro.csv",
    "C": "phase4/monomers/minima/Ac-_4R_-Clp-OMe.csv",
}
# Shoulders & Raines 2009 Tables 3 and 4: E_endo - E_exo (kcal/mol), where given
LITERATURE_ENDO_MINUS_EXO = {"P": -0.41, "f": -0.61, "F": 0.85}


def load(pattern):
    files = sorted(glob.glob(P + pattern))
    if not files:
        raise FileNotFoundError(P + pattern)
    d = pd.concat(
        [pd.read_csv(f, keep_default_na=False) for f in files], ignore_index=True
    )
    d["icode"] = d.icode.astype(str)
    # unit terms are empty for the last residue of a segment (no residue i+1)
    for c in [c for c in d.columns if c.startswith(("amide_", "plane_"))]:
        d[c] = d[c].astype(float)
    return d


def add_roles(d):
    """Role from the Gly register of each chain; drops rows near chain ends."""
    out = []
    for _, rows in d.groupby(["entry", "chain"]):
        gly = rows[rows.resname == "GLY"].resseq % 3
        if gly.empty:
            raise ValueError(f"No Gly in {rows.entry.iloc[0]} {rows.chain.iloc[0]}")
        g0 = gly.mode().iloc[0]
        chain = rows.assign(role=((rows.resseq - g0) % 3).map({0: "G", 1: "X", 2: "Y"}))
        lo, hi = chain.resseq.min(), chain.resseq.max()
        out.append(
            chain[(chain.resseq >= lo + END_MARGIN) & (chain.resseq <= hi - END_MARGIN)]
        )
    return pd.concat(out, ignore_index=True)


def summary(g):
    return pd.Series(
        {
            "n": len(g),
            **{c: g[c].median() for c in TERMS},
            "endo": (g.pucker == "endo").mean()
            if (g.pucker != "none").any()
            else np.nan,
            "hb_o": g.hbond_v_xc_o.median(),
        }
    )


pd.set_option("display.width", 200)

# ---- crystals ----
xtal = load("crystal_contacts/*.csv")
trx = xtal[xtal.entry.isin(["4HU7", "4HUA", "4HU9"])]
col = add_roles(xtal[~xtal.entry.isin(["4HU7", "4HUA", "4HU9"])])
col = col[col.segment_end == 0]
print("1. Collagen crystals: median per entry, role and residue (kcal/mol, A, deg)")
print(
    col.groupby(["entry", "role", "resname"])
    .apply(summary, include_groups=False)
    .round(2)
    .to_string()
)

UNITS = ("group", "amide", "plane")
for u in UNITS:
    col[f"{u}_v_cl_free"] = col[f"{u}_v_cl"] - col[f"{u}_monopole"]
print(
    "\n1b. Yaa row (O(Xaa)...C'(Yaa)) by group definition: C=O groups, O=C-N-H units,"
    " peptide planes (medians; V_cl, V_cl - monopole, V_xc; kcal/mol)"
)
YAA = {
    "PPG 1K6F": ("1K6F", "PRO"),
    "PPG 2CUO": ("2CUO", "PRO"),
    "PPG 3AH9": ("3AH9", "PRO"),
    "POG 3B0S": ("3B0S", "HYP"),
    "OOG 1WZB": ("1WZB", "HYP"),
    "3A19 Pro": ("3A19", "PRO"),
    "3A19 Hyp": ("3A19", "HYP"),
}
y = col[(col.role == "Y")].dropna(subset=["plane_v_cl"])
rows = {}
for label, (entry, resname) in YAA.items():
    sub = y[(y.entry == entry) & (y.resname == resname)]
    rows[label] = {
        "n": len(sub),
        **{
            f"{u}_{t}": sub[f"{u}_{t}"].median()
            for u in UNITS
            for t in ("q_donor", "v_cl", "v_cl_free", "v_xc")
        },
    }
yt = pd.DataFrame(rows).T
for u in UNITS:
    print(f"  {u}:")
    print(
        yt[["n", f"{u}_q_donor", f"{u}_v_cl", f"{u}_v_cl_free", f"{u}_v_xc"]]
        .round(2)
        .to_string()
    )
print(
    "  3A19 Hyp - Pro at Yaa (same crystal): "
    + "  ".join(
        f"{u} V_cl {yt.loc['3A19 Hyp', f'{u}_v_cl'] - yt.loc['3A19 Pro', f'{u}_v_cl']:+.2f}"
        f" / -mono {yt.loc['3A19 Hyp', f'{u}_v_cl_free'] - yt.loc['3A19 Pro', f'{u}_v_cl_free']:+.2f}"
        f" / V_xc {yt.loc['3A19 Hyp', f'{u}_v_xc'] - yt.loc['3A19 Pro', f'{u}_v_xc']:+.2f}"
        for u in UNITS
    )
)

print(
    "\n2. Host-guest pairs: guest residue minus host residues of the same role, same crystal"
)
GUESTS = {
    "3A0A": ("X", "HYP"),
    "3A19": ("X", "HYP"),
    "1X1K": ("Y", "HZP"),
    "3B2C": ("X", "HZP"),
    "2G66": ("X", "HY3"),
}
for entry, (role, guest) in GUESTS.items():
    sub = col[(col.entry == entry) & (col.role == role)]
    g, h = sub[sub.resname == guest], sub[sub.resname != guest]
    print(
        f"  {entry} {guest} at {role} (n={len(g)}) vs {'/'.join(sorted(h.resname.unique()))}"
        f" (n={len(h)}): "
        + "  ".join(f"{c} {g[c].median() - h[c].median():+.2f}" for c in TERMS)
        + f"  endo {(g.pucker == 'endo').mean():.2f} vs {(h.pucker == 'endo').mean():.2f}"
    )
    # the contact that the guest's carbonyl donates into: row of the next residue
    nxt = col[(col.entry == entry) & (col.resname_prev == guest)]
    ref = col[
        (col.entry == entry)
        & (col.role == {"X": "Y", "Y": "G"}[role])
        & (col.resname_prev != guest)
    ]
    print(
        "      next row (O(guest)...C'(i+1)) minus host: "
        + "  ".join(
            f"{c} {nxt[c].median() - ref[c].median():+.2f}"
            for c in ("d", "v_xc", "v_cl", "group_v_xc")
        )
    )

print(
    "\n3. Thioredoxin: residue 76 (Pro / 4R-FPro / 4S-FPro) and its neighbours, chain A"
)
t = trx[(trx.chain == "A") & trx.resseq.between(75, 78)]
print(
    t[
        [
            "entry",
            "resseq",
            "resname",
            "pucker",
            "omega",
            "d",
            "theta",
            "v_xc",
            "v_cl",
            "group_v_xc",
            "group_v_cl",
        ]
    ]
    .round(2)
    .to_string(index=False)
)
base = trx[trx.entry == "4HU7"].set_index(["chain", "resseq"])
for e in ("4HUA", "4HU9"):
    diff = (
        trx[trx.entry == e].set_index(["chain", "resseq"]).v_xc - base.v_xc
    ).dropna()
    far = diff[[abs(r - 76) > 3 for _, r in diff.index]]
    print(
        f"  {e} - 4HU7 V_xc beyond residues 73-79: max |diff| {far.abs().max():.2f},"
        f" median |diff| {far.abs().median():.3f} kcal/mol (n={len(far)})"
    )

# ---- in-silico variants ----
runs = pd.DataFrame(
    [json.loads(Path(f).read_text()) for f in sorted(glob.glob(P + "variants/*.json"))]
)
runs["E"] = runs.energy_ev * KCAL
runs["dE_per_ring"] = (
    runs.E - runs.groupby("variant").E.transform("min")
) / runs.n_rings
print(
    f"\n4. Variants: {runs.variant.nunique()} variants, {len(runs)} relaxations,"
    f" {(~runs.converged).sum()} not converged"
)
print(
    runs.pivot_table(
        index="variant", columns=["x_pucker", "y_pucker"], values="dE_per_ring"
    )
    .round(2)
    .to_string()
)
print("  (kcal/mol per ring above the variant's lowest combination)")
best = runs.loc[runs.groupby("variant").E.idxmin()].set_index("variant")
print(
    best[
        ["x_pucker", "y_pucker", "n_pucker_changed", "n_start_clashes", "fmax"]
    ].to_string()
)

var = add_roles(load("variant_contacts/*.csv"))
var = var.merge(runs[["entry", "variant", "x_pucker", "y_pucker"]], on="entry")
low = var[var.entry.isin(best.entry)]
per = low.pivot_table(
    index="variant",
    columns="role",
    values=["d", "v_xc", "v_cl", "group_v_xc", "group_v_cl"],
    aggfunc="median",
)
per.columns = [f"{t}_{r}" for t, r in per.columns]
per["hb_xaa_o"] = low[low.role == "X"].groupby("variant").hbond_v_xc_o.median()
for t in ("v_xc", "group_v_xc", "group_v_cl", "v_cl"):
    per[f"{t}_triplet"] = per[[f"{t}_{r}" for r in "XYG"]].sum(axis=1)
per["Tm"] = per.index.map(TM)
print(
    "\n5. Lowest-energy pucker combination per variant: medians over the central triplets"
)
cols = [
    "Tm",
    "d_Y",
    "v_xc_Y",
    "v_cl_Y",
    "group_v_xc_Y",
    "group_v_cl_Y",
    "d_X",
    "v_xc_X",
    "group_v_xc_X",
    "v_xc_G",
    "hb_xaa_o",
    "v_xc_triplet",
    "group_v_xc_triplet",
    "group_v_cl_triplet",
]
print(per[cols].sort_values("Tm", ascending=False).round(2).to_string())

print(
    "\n6. Spearman of T_m with -value: + means a shorter contact or a more attractive"
    " (less repulsive) term goes with higher T_m; 'no helix' ranks lowest"
)
helix = per[np.isfinite(per.Tm)]
for c in cols[1:]:
    print(
        f"  {c:20s} all n={len(per)} {spearmanr(per.Tm, -per[c])[0]:+.2f}"
        f" | helix-formers n={len(helix)} {spearmanr(helix.Tm, -helix[c])[0]:+.2f}"
    )
per.to_csv(RESULTS / "06_collagen/variants_summary.csv")

print("\n7. Preorganization: free-residue pucker preference (trans Ac-Xaa-OMe, UMA)")
pre = {}
for code, path in MONOMERS.items():
    m = pd.read_csv(N + path)
    m = m[m.isomer == "trans"]
    e = m.energy_ev * KCAL
    w = np.exp(-(e - e.min()) / KT)
    p_endo = w[m.pucker == "endo"].sum() / w.sum()
    lowest = e.groupby(m.pucker).min()
    pre[code] = {
        "p_endo": p_endo,
        "dE_endo_minus_exo": lowest["endo"] - lowest["exo"],
        "literature": LITERATURE_ENDO_MINUS_EXO.get(code, np.nan),
    }
pre = pd.DataFrame(pre).T
print(pre.round(2).to_string())
per["penalty"] = [
    -KT * (np.log(pre.p_endo[v[0]]) + np.log(1 - pre.p_endo[v[1]])) for v in per.index
]
print(per[["Tm", "penalty"]].sort_values("penalty").round(2).to_string())
helix = per[np.isfinite(per.Tm)]
print(
    f"  Spearman T_m vs -penalty: all n={len(per)} {spearmanr(per.Tm, -per.penalty)[0]:+.2f}"
    f" | helix-formers n={len(helix)} {spearmanr(helix.Tm, -helix.penalty)[0]:+.2f}"
)
nohelix = per[~np.isfinite(per.Tm)]
print(
    f"  penalty: helix-formers median {helix.penalty.median():.2f}, max {helix.penalty.max():.2f};"
    f" no helix median {nohelix.penalty.median():.2f}, min {nohelix.penalty.min():.2f} kcal/mol"
)
per.to_csv(RESULTS / "06_collagen/variants_summary.csv")
