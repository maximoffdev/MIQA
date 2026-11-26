"""Extract the NBO n->pi* energies and O...C distances of the Bartlett et al. 2013
fragments from their SI spreadsheet into data/nbo/bartlett2013_nbo.csv
(run once in the prep environment, python -I; needs the SI .xls under $NPISTAR_WORK/literature).

Bartlett, G. J.; Newberry, R. W.; VanVeller, B.; Raines, R. T.; Woolfson, D. N.
J. Am. Chem. Soc. 2013, 135, 18682-18688, doi:10.1021/ja4106122 (SI 4: .xls).
E(2) at B3LYP/6-311++G(2d,p), NBO 3.1; summed over both Asn side-chain O lone pairs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import DATA, work

xls = pd.read_excel(
    work() / "literature/PMC3940535/NIHMS546185-supplement-3_si_004.xls",
    sheet_name=None,
)
rows = []
for nbo_sheet, geo_sheet, kind in (
    ("Asn local NBO", "Asn-local", "local"),
    ("Asn non-local NBO", "Asn non-local", "nonlocal"),
):
    nbo, geo = xls[nbo_sheet], xls[geo_sheet]
    geo = geo.assign(
        key=geo["pdb-chain"].astype(str).str.strip() + "_" + geo["ASN ID"].astype(str)
    )
    for _, r in nbo.iterrows():
        pdb_chain, asn = str(r.iloc[0]).strip(), int(r.iloc[1])
        match = geo[geo.key == f"{pdb_chain}_{asn}"]
        if len(match) != 1:
            raise ValueError(f"{pdb_chain} {asn}: {len(match)} rows in {geo_sheet}")
        rows.append(
            {
                "key": f"{pdb_chain}_{asn}",
                "pdb_id": pdb_chain[:4],
                "chain": pdb_chain[4:],
                "asn_id": asn,
                "set": kind,
                "o_c_distance": float(match.o_c_distance.iloc[0]),
                "e_npi": float(r["E(n->pi*) total"]),
                "e_nsigma": float(r["E(n->sigma*) total"]),
            }
        )
out = pd.DataFrame(rows)
out.to_csv(DATA / "nbo/bartlett2013_nbo.csv", index=False)
print(
    f"{len(out)} fragments ({(out.set == 'local').sum()} local, {(out.set == 'nonlocal').sum()} non-local)"
)
