"""Phase 3: backbone O(i-1)...C'(i) contacts in the non-redundant sub-Å proteins
(run in the prep environment, python -I).

Inputs: $NPISTAR_WORK/phase3/contacts/*.csv (MIQA per residue), $NPISTAR_WORK/phase3/
annotations.csv (DSSP, B-factors of the deposited model), data/proteins/protein_set.csv.
Outputs: $NPISTAR_WORK/phase3/contacts_annotated.csv (all columns), results/05_proteins/
residue_contacts.csv.gz (the columns the figures use), results/05_proteins/
pyramidalization_partials.csv.
Contact window as in Bartlett et al. 2010 (Nat. Chem. Biol. 6, 615): d <= 3.22 A (sum of
the van der Waals radii of O and C) and 99 <= theta <= 119 deg.
E(2) estimate from the NBO calibration: least-squares line of the NBO E(2) (M06-2X/
jun-cc-pVDZ) on -V_xc of the Bartlett 2013 fragments
(results/02_nbo_calibration/nbo_vs_miqa_conditioned.csv).
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from common.paths import DATA, RESULTS, work

P = f"{work()}/phase3/"
SS = {
    "H": "alpha",
    "G": "3_10",
    "I": "pi",
    "P": "PPII",
    "E": "beta",
    "B": "bridge",
    "T": "turn",
    "S": "bend",
    "-": "coil",
}

c = pd.concat(
    [
        pd.read_csv(f, keep_default_na=False)
        for f in sorted(glob.glob(P + "contacts/*.csv"))
    ]
)
ann = pd.read_csv(P + "annotations.csv", keep_default_na=False)
sel = pd.read_csv(DATA / "proteins/protein_set.csv", keep_default_na=False)
for t in (c, ann):
    t["icode"] = t.icode.astype(str)
    t["auth_chain"] = t.auth_chain.astype(str)
d = c.merge(ann, on=["entry", "auth_chain", "resseq", "icode"], how="left")
missing = d.dssp.isna().mean()
d = d.merge(sel[["entry", "resolution", "rfree", "refinement"]], on="entry")
d["ss"] = d.dssp.map(SS)
d["shelxl"] = d.refinement.str.contains("SHELX")
d["cis"] = d.omega.abs() < 90
d["window"] = (d.d <= 3.22) & d.theta.between(99, 119) & ~d.cis
_nbo = pd.read_csv(RESULTS / "02_nbo_calibration/nbo_vs_miqa_conditioned.csv")
E2_SLOPE, E2_INTERCEPT = np.polyfit(-_nbo.vxc, _nbo.E_npi, 1)
print(
    f"NBO calibration: E(2) = {E2_SLOPE:.2f} (-V_xc) {E2_INTERCEPT:+.2f} kcal/mol (n = {len(_nbo)})"
)
d["e2"] = E2_SLOPE * (-d.v_xc) + E2_INTERCEPT
for col in ("b_c", "b_o", "b_n"):
    d[col] = pd.to_numeric(d[col], errors="coerce")
print(
    f"{d.entry.nunique()} proteins, {len(d)} residues; no DSSP match {missing:.1%};"
    f" segment ends {d.segment_end.mean():.1%}; cis {d.cis.sum()}"
)
d = d[(d.segment_end == 0) & d.ss.notna()]

# 1. contact quantities by secondary structure
print(
    "\n1. By DSSP class (trans peptides): median d, fraction in window, median V_xc,"
    " group V_xc, group V_cl (kcal/mol)"
)
g = d[~d.cis].groupby("ss")
print(
    pd.DataFrame(
        {
            "n": g.size(),
            "d": g.d.median(),
            "in_window": g.window.mean(),
            "v_xc": g.v_xc.median(),
            "group_v_xc": g.group_v_xc.median(),
            "group_v_cl": g.group_v_cl.median(),
            "pyr_mA": g.pyramidalization.median() * 1000,
        }
    )
    .round(3)
    .sort_values("v_xc")
    .to_string()
)
print(
    f"cis peptides (no contact control): n={d.cis.sum()}, median d {d[d.cis].d.median():.2f},"
    f" V_xc {d[d.cis].v_xc.median():.2f}, group V_xc {d[d.cis].group_v_xc.median():.2f}"
)

# 2. per-protein totals; through-bond baseline = median V_xc of the cis peptides
baseline = d[d.cis].v_xc.median()
d["excess_v_xc"] = d.v_xc - baseline
tot = d.groupby("entry").agg(
    n=("v_xc", "size"),
    win=("window", "sum"),
    excess=("excess_v_xc", lambda e: e[d.loc[e.index, "window"]].sum()),
    e2=("e2", lambda e: e[d.loc[e.index, "window"]].sum()),
)
print(
    f"\n2. Per 100 residues (median over proteins): contacts in window"
    f" {(100 * tot.win / tot.n).median():.1f}; excess V_xc of in-window contacts over the"
    f" cis baseline ({baseline:+.2f}) {(100 * tot.excess / tot.n).median():+.0f} kcal/mol;"
    f" NBO-calibrated E(2) {(100 * tot.e2 / tot.n).median():.0f} kcal/mol"
    f" (calibration range of V_xc {_nbo.vxc.min():+.1f} to {_nbo.vxc.max():+.1f})"
)
alpha_v_xc = d[d.ss == "alpha"].v_xc.median()
print(
    f"   calibrated E(2) at the median V_xc of alpha-helical residues ({alpha_v_xc:+.2f}):"
    f" {E2_SLOPE * -alpha_v_xc + E2_INTERCEPT:.2f} kcal/mol"
)
print(
    f"   V_xc of in-window contacts: median {d[d.window].v_xc.median():+.2f}, IQR {d[d.window].v_xc.quantile(0.25):+.2f} to {d[d.window].v_xc.quantile(0.75):+.2f}"
)


def partial(df, y, x, covariates):
    def ranks(s):
        return rankdata(s)

    Z = np.column_stack(
        [np.ones(len(df))]
        + [ranks(df[v]) for v in covariates if df[v].dtype != bool]
        + [df[v].astype(float) for v in covariates if df[v].dtype == bool]
    )

    def res(v):
        return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]

    return np.corrcoef(res(ranks(df[y])), res(ranks(df[x])))[0, 1]


# 3. pyramidalization test
print("\n3. Pyramidalization of C'(i) towards O(i-1) vs IQA terms (trans, d < 4 A)")
t = d[(~d.cis) & (d.d < 4.0)].dropna(subset=["b_c"]).copy()
for k in SS.values():
    t["is_" + k] = t.ss == k
cov_geom = ["d", "theta"]
cov_all = (
    cov_geom
    + ["b_c", "hbond_v_xc_o", "hbond_v_xc_o_prev"]
    + ["is_" + k for k in ("alpha", "3_10", "beta", "PPII", "turn")]
)
pyr_rows = []
for label, sub in (
    ("all", t),
    ("SHELXL", t[t.shelxl]),
    ("other programs", t[~t.shelxl]),
):
    print(f"  {label}: n={len(sub)} ({sub.entry.nunique()} proteins)")
    for x in ("v_xc", "v_cl", "group_v_xc", "group_v_cl"):
        row = {
            "subset": label,
            "n": len(sub),
            "proteins": sub.entry.nunique(),
            "term": x,
            "rho": spearmanr(sub.pyramidalization, -sub[x])[0],
            "partial_geometry": -partial(sub, "pyramidalization", x, cov_geom),
            "partial_all": -partial(sub, "pyramidalization", x, cov_all),
        }
        pyr_rows.append(row)
        print(
            f"    {x:11s} rho {row['rho']:+.2f}  | partial (d, theta) {row['partial_geometry']:+.2f}"
            f"  | partial (all covariates) {row['partial_all']:+.2f}"
        )
pd.DataFrame(pyr_rows).to_csv(
    RESULTS / "05_proteins/pyramidalization_partials.csv", index=False
)
print(
    "  (sign: + means a stronger, more negative, term goes with more pyramidalization)"
)
# 4. group definitions: QTAIM C=O groups carry ~ +0.3 e, so their V_cl contains a
# monopole repulsion; amide units (O=C-N-H) carry ~ -0.5 e; peptide planes without
# the shared CA(i) are ~ neutral
print(
    "\n4. Group definitions (medians; kcal/mol, e): in-window contacts, cis peptides,"
    " alpha and beta (trans, rows with residue i+1)"
)
d["window_or_cis"] = np.where(d.window, "in window", np.where(d.cis, "cis", "other"))
for u in ("group", "amide", "plane"):
    for t in ("e_inter", "v_cl", "v_xc", "q_donor", "q_acceptor", "monopole"):
        # empty only where residue i+1 is missing (segment ends)
        d[f"{u}_{t}"] = pd.to_numeric(d[f"{u}_{t}"].replace("", np.nan))
    d[f"{u}_v_cl_free"] = d[f"{u}_v_cl"] - d[f"{u}_monopole"]
for label, rows in (
    ("in window", d[d.window]),
    ("cis", d[d.cis]),
    ("alpha", d[~d.cis & (d.ss == "alpha")]),
    ("beta", d[~d.cis & (d.ss == "beta")]),
):
    sub = rows.dropna(subset=["plane_v_cl"])
    print(f"  {label} (n={len(sub)})")
    for u in ("group", "amide", "plane"):
        print(
            f"    {u:6s} q {sub[f'{u}_q_donor'].median():+.2f}/{sub[f'{u}_q_acceptor'].median():+.2f}"
            f"  V_cl {sub[f'{u}_v_cl'].median():+7.2f} (repulsive {(sub[f'{u}_v_cl'] > 0).mean():.0%})"
            f"  monopole {sub[f'{u}_monopole'].median():+6.2f}"
            f"  V_cl - monopole {sub[f'{u}_v_cl_free'].median():+7.2f}"
            f" (repulsive {(sub[f'{u}_v_cl_free'] > 0).mean():.0%})"
            f"  V_xc {sub[f'{u}_v_xc'].median():+7.2f}"
        )
w, c = d[d.window].dropna(subset=["plane_v_cl"]), d[d.cis].dropna(subset=["plane_v_cl"])
print("  in window minus cis (medians):")
for u in ("group", "amide", "plane"):
    print(
        f"    {u:6s} V_cl {w[f'{u}_v_cl'].median() - c[f'{u}_v_cl'].median():+6.2f}"
        f"  V_cl - monopole {w[f'{u}_v_cl_free'].median() - c[f'{u}_v_cl_free'].median():+6.2f}"
        f"  V_xc {w[f'{u}_v_xc'].median() - c[f'{u}_v_xc'].median():+6.2f}"
    )
d.to_csv(P + "contacts_annotated.csv", index=False)
SLIM = [
    "entry",
    "auth_chain",
    "resseq",
    "icode",
    "resname",
    "ss",
    "cis",
    "window",
    "d",
    "theta",
    "omega",
    "pyramidalization",
    "b_c",
    "v_xc",
    "v_cl",
] + [
    f"{u}_{t}"
    for u in ("group", "amide", "plane")
    for t in ("v_xc", "v_cl", "q_donor", "q_acceptor")
]
d[SLIM].round(5).to_csv(
    RESULTS / "05_proteins/residue_contacts.csv.gz",
    index=False,
    compression={"method": "gzip", "mtime": 0},  # byte-identical reruns
)
