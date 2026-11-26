"""Join the Bartlett 2013 NBO energies with the MIQA terms of the same fragments
(run in the prep environment, python -I).

Inputs: data/nbo/bartlett2013_nbo.csv and the MIQA contacts of the fragments
($NPISTAR_WORK/results/bartlett/contacts_<charge model>.csv, npistar_predict_contacts).
Each NBO row is matched to the fragment file <pdb>[chain]_<asn>_<partner> and to the
contact whose O...C distance equals the spreadsheet value (within 0.01 A). Fragments
without a match are listed. Writes results/02_nbo_calibration/nbo_vs_miqa_<model>.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import DATA, RESULTS, work

MATCH_A = 0.01
nbo = pd.read_csv(DATA / "nbo/bartlett2013_nbo.csv")
for model in ("conditioned", "unconditioned"):
    c = pd.read_csv(work() / f"results/bartlett/contacts_{model}.csv")
    c["pdb4"] = c.structure.str[:4].str.upper()
    c["asn_id"] = c.structure.str.split("_").str[1].astype(int)
    rows, missing = [], []
    for _, r in nbo.iterrows():
        cand = c[(c.pdb4 == r.pdb_id.upper()) & (c.asn_id == r.asn_id)]
        if cand.empty:
            missing.append(f"{r.key}: no MIQA fragment")
            continue
        best = cand.iloc[(cand.d - r.o_c_distance).abs().argmin()]
        if abs(best.d - r.o_c_distance) > MATCH_A:
            missing.append(
                f"{r.key}: closest contact {best.d:.3f} A vs {r.o_c_distance:.3f} A"
            )
            continue
        rows.append(
            {
                "key": r.key,
                "set": r.set,
                "d_sheet": r.o_c_distance,
                "d_ours": best.d,
                "theta": best.theta,
                "E_npi": r.e_npi,
                "E_nsig": r.e_nsigma,
                "vxc": best.v_xc,
                "vcl": best.v_cl,
                "einter": best.e_inter,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / f"02_nbo_calibration/nbo_vs_miqa_{model}.csv", index=False)
    print(f"{model}: {len(out)} of {len(nbo)} fragments matched; unmatched: {missing}")
