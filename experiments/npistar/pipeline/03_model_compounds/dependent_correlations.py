"""Tests of 'V_xc tracks the reference better than V_cl' (run in the prep environment, python -I).

Two correlations with the same reference y are dependent, so their difference is
tested directly:
- paired bootstrap of delta_rho = rho(y, x1) - rho(y, x2), resampling molecules
  (``N_BOOT`` resamples; one generator per test, seeded by SEED and the test's identity,
  so adding or removing a test does not change the others): 95 % percentile CI and the one-sided p, the
  fraction of resamples with delta_rho <= 0;
- Steiger's (1980) Z for dependent correlations sharing y, on Fisher-z transformed
  Spearman coefficients (approximate for ranks; reported alongside the bootstrap).

Part A uses the trans - cis tables (C=O groups): Phase 2 (OMe esters in water, Newberry
1-6, acid -> carboxylate), Phase 2b (Pandey all / 4R / 4S), Phase 2c (explicit-water
snapshots) and the Bartlett NBO calibration.

Part B repeats the Phase 2/2b tests for each group definition of
npistar_minima_contacts.py (C=O groups, amide units, peptide-plane units), with V_cl as
is and without the monopole energy of the units' net charges (V_cl - q_D q_A / R).

The independent Phase 2 and 2b series are pooled: per bootstrap resample, the
n-weighted mean delta_rho (Ac-Pro-OMe is in the OMe, Newberry and Pandey series).
Signs as in the plan: rho(dG_exp, dV) > 0 means a more negative (stronger) trans - cis
term goes with a stronger trans preference; for NBO, rho(E(n->pi*), -V).
"""

from __future__ import annotations

import glob
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import RESULTS as RESULTS_DIR
from common.paths import work

N = f"{work()}/"
KT = 0.0019872 * 298.15
KCAL = 23.060548
N_BOOT = 10000
SEED = 20261123
POOLED = (
    "Phase 2 OMe esters (water)",
    "Phase 2 Newberry 1-6",
    "Phase 2 acid -> carboxylate (paired dd)",
    "Phase 2b Pandey all",
)
UNITS = ("group", "amide", "plane")
OUT = RESULTS_DIR / "03_model_compounds/dependent_correlations.csv"
TESTS = []  # one row per test, written to OUT for the figure and tables


def rho(y, x):
    return spearmanr(y, x)[0]


def steiger_z(r1, r2, r12, n):
    z1, z2 = np.arctanh(r1), np.arctanh(r2)
    rbar2 = (r1**2 + r2**2) / 2
    f = min((1 - r12) / (2 * (1 - rbar2)), 1.0)
    h = (1 - f * rbar2) / (1 - rbar2)
    return (z1 - z2) * np.sqrt((n - 3) / (2 * (1 - r12) * h))


def compare(label, y, x1, x2, names, part):
    y, x1, x2 = (np.asarray(v, dtype=float) for v in (y, x1, x2))
    r1, r2, r12 = rho(y, x1), rho(y, x2), rho(x1, x2)
    n = len(y)
    rng = np.random.default_rng(
        [SEED, zlib.crc32(f"{part}|{label}|{names[0]}|{names[1]}".encode())]
    )
    boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        k = rng.integers(0, n, n)
        boot[b] = rho(y[k], x1[k]) - rho(y[k], x2[k])
    boot = boot[np.isfinite(boot)]
    z = steiger_z(r1, r2, r12, n)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(
        f"  {label:40s} n={n:3d} {names[0]} {r1:+.2f} vs {names[1]} {r2:+.2f}"
        f" (r12 {r12:+.2f}) | delta {r1 - r2:+.2f} CI [{lo:+.2f}, {hi:+.2f}]"
        f" p_boot {np.mean(boot <= 0):.3f} | Steiger Z {z:+.2f} p {1 - norm.cdf(z):.3f}"
    )
    TESTS.append(
        {
            "part": part,
            "series": label,
            "x1": names[0],
            "x2": names[1],
            "n": n,
            "rho1": r1,
            "rho2": r2,
            "r12": r12,
            "delta": r1 - r2,
            "ci_low": lo,
            "ci_high": hi,
            "p_boot": np.mean(boot <= 0),
            "steiger_z": z,
            "p_steiger": 1 - norm.cdf(z),
        }
    )
    return boot


def pooled(parts, label, part, names):
    n = np.array([p[0] for p in parts], dtype=float)
    k = min(len(p[1]) for p in parts)
    boot = np.average(np.array([p[1][:k] for p in parts]), axis=0, weights=n)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(
        f"  {'pooled: ' + label:40s} n={int(n.sum()):3d} mean delta {boot.mean():+.2f}"
        f" CI [{lo:+.2f}, {hi:+.2f}] p_boot {np.mean(boot <= 0):.3f}"
    )
    TESTS.append(
        {
            "part": part,
            "series": "pooled",
            "x1": names[0],
            "x2": names[1],
            "n": int(n.sum()),
            "delta": boot.mean(),
            "ci_low": lo,
            "ci_high": hi,
            "p_boot": np.mean(boot <= 0),
        }
    )


def phase2_series(m, pb, cols):
    """Published series from the Phase 2 table ``m`` (index: sanitized name) and the
    Pandey table ``pb``, restricted to ``cols`` plus dG_exp."""
    keep = ["dG_exp", *cols]
    ome = m[(m.c_terminus == "OMe") & m.series.str.startswith("kubyshkin")]
    nw = m[m.series.str.startswith("newberry")]
    pro = m.loc[["Ac-Pro-OMe"]].assign(dG_exp=-KT * np.log(4.6))
    acid = m[m.c_terminus == "OH"].set_index("residue")
    salt = m[m.c_terminus == "O(-)"].set_index("residue")
    return {
        "Phase 2 OMe esters (water)": ome[keep],
        "Phase 2 Newberry 1-6": pd.concat([pro, nw])[keep],
        "Phase 2 acid -> carboxylate (paired dd)": salt[keep] - acid[keep],
        "Phase 2b Pandey all": pb[keep],
        "Phase 2b Pandey 4R": pb[pb.residue.str.startswith("4R")][keep],
        "Phase 2b Pandey 4S": pb[pb.residue.str.startswith("4S")][keep],
    }


def run(series, pairs, part):
    for x1, x2 in pairs:
        print(f"\n{x1} vs {x2}  (rho with dG_exp)")
        parts = []
        for label, frame in series.items():
            s = frame.dropna(subset=["dG_exp", x1, x2])
            boot = compare(label, s.dG_exp, s[x1], s[x2], (x1, x2), part)
            if label in POOLED:
                parts.append((len(s), boot))
        pooled(parts, f"{x1} - {x2}", part, (x1, x2))


def sanitize(name):
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", name)


def trans_minus_cis(pattern):
    """Boltzmann (298 K, UMA energies) trans - cis of every term, per molecule."""
    d = pd.concat(
        [pd.read_csv(f) for f in sorted(glob.glob(N + pattern))], ignore_index=True
    )
    if d.empty:
        raise FileNotFoundError(N + pattern)
    for u in UNITS:
        d[f"{u}_v_cl_free"] = d[f"{u}_v_cl"] - d[f"{u}_monopole"]
    terms = [c for c in d.columns if c.startswith(UNITS)]
    d["e"] = d.energy_ev * KCAL
    rows = {}
    for (name, iso), g in d.groupby(["name", "isomer"]):
        w = np.exp(-(g.e - g.e.min()) / KT)
        rows[(sanitize(name), iso)] = g[terms].mul(w, axis=0).sum() / w.sum()
    b = pd.DataFrame(rows).T
    return b.xs("trans", level=1) - b.xs("cis", level=1)


m = pd.read_csv(
    RESULTS_DIR / "03_model_compounds/trans_minus_cis_with_exp.csv", index_col=0
)
pb = pd.read_csv(
    RESULTS_DIR / "03_model_compounds/pandey_trans_minus_cis.csv", index_col=0
)
m, pb = m.dropna(subset=["dG_exp"]), pb.dropna(subset=["dG_exp"])

print("=== A. Published tables (C=O groups) ===")
solv = pd.read_csv(
    RESULTS_DIR / "04_explicit_water/trans_minus_cis_solvated.csv", index_col=0
)
series = phase2_series(m, pb, ["v_xc", "v_cl", "group_v_xc", "group_v_cl"])
series["Phase 2c water, OMe esters"] = solv[
    (solv.c_terminus == "OMe") & solv.series.str.startswith("kubyshkin", na=False)
]
series["Phase 2c water, Pandey all"] = solv[solv.series == "pandey2013"]
run(
    series,
    [("v_xc", "v_cl"), ("group_v_xc", "group_v_cl"), ("group_v_xc", "v_cl")],
    "A",
)
print("\nBartlett 2013 fragments: rho with NBO E(n->pi*)")
for model in ("conditioned", "unconditioned"):
    b = pd.read_csv(RESULTS_DIR / f"02_nbo_calibration/nbo_vs_miqa_{model}.csv")
    compare(
        f"{model} charges, -V_xc vs -V_cl",
        b.E_npi,
        -b.vxc,
        -b.vcl,
        ("-V_xc", "-V_cl"),
        "bartlett",
    )

print("\n=== B. Group definitions (Phase 2/2b MIQA rerun with unit columns) ===")
units2 = trans_minus_cis("phase2/miqa_units/contacts_part*.csv")
units2b = trans_minus_cis("phase2b/miqa_units/contacts_part*.csv")
unit_cols = list(units2.columns)
m_u = m[["c_terminus", "series", "residue", "dG_exp"]].join(units2, how="inner")
pb_u = pb[["residue", "dG_exp"]].join(units2b, how="inner")
check = m_u.group_v_cl.sub(m.group_v_cl.reindex(m_u.index)).abs().max()
print(
    f"C=O group V_cl, rerun vs published trans - cis: max |diff| {check:.3f} kcal/mol;"
    f" molecules {len(m_u)} / {len(m)} (Phase 2), {len(pb_u)} / {len(pb)} (Pandey)"
)
print("\nmean trans - cis net charges and monopole (Phase 2 + 2b):")
both = pd.concat([units2, units2b])
for u in UNITS:
    print(
        f"  {u:6s} V_cl {both[f'{u}_v_cl'].mean():+6.2f}  monopole {both[f'{u}_monopole'].mean():+6.2f}"
        f"  V_cl - monopole {both[f'{u}_v_cl_free'].mean():+6.2f}  V_xc {both[f'{u}_v_xc'].mean():+6.2f}"
    )
series = phase2_series(m_u, pb_u, unit_cols)
run(
    series,
    [(f"{u}_v_xc", f"{u}_v_cl") for u in UNITS]
    + [(f"{u}_v_xc", f"{u}_v_cl_free") for u in UNITS],
    "B",
)
pd.DataFrame(TESTS).to_csv(OUT, index=False)

# median QTAIM net charges of the fragments over all minima of the neutral compounds
# (Table 2)
minima = pd.concat(
    [
        pd.read_csv(f)
        for f in sorted(
            glob.glob(N + "phase2/miqa_units/*.csv")
            + glob.glob(N + "phase2b/miqa_units/*.csv")
        )
    ],
    ignore_index=True,
)
minima = minima[~minima.name.str.contains("(-)", regex=False)]
charges = {"atoms": ("q_acyl_x", "q_cterm_c")} | {
    u: (f"{u}_q_donor", f"{u}_q_acceptor") for u in UNITS
}
pd.DataFrame(
    [
        {
            "fragment": u,
            "q_donor": minima[d].median(),
            "q_acceptor": minima[a].median(),
            "n_minima": len(minima),
        }
        for u, (d, a) in charges.items()
    ]
).to_csv(RESULTS_DIR / "03_model_compounds/fragment_charges.csv", index=False)
print(f"\nwrote {OUT}")
