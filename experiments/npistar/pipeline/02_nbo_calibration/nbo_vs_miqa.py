"""Join the NBO n->pi* energies of the Bartlett 2013 fragments (M06-2X/jun-cc-pVDZ,
data/nbo/nbo_e2_m062x.csv) with the MIQA terms of the same O...C contact
(run in the prep environment, python -I).

MIQA contacts: $NPISTAR_WORK/results/bartlett/contacts_<charge model>.csv
(npistar_predict_contacts on data/nbo/bartlett2013_fragments/*.xyz), matched by
fragment file and donor O / acceptor C index; raises if a fragment has no contact.
Writes results/02_nbo_calibration/nbo_vs_miqa_<model>.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import DATA, RESULTS, work

MATCH_A = 0.01
nbo = pd.read_csv(DATA / "nbo/nbo_e2_m062x.csv")
for model in ("conditioned", "unconditioned"):
    contacts = pd.read_csv(work() / f"results/bartlett/contacts_{model}.csv")
    m = nbo.merge(
        contacts,
        left_on=["file", "donor_o", "acceptor_c"],
        right_on=["structure", "donor_o", "acceptor_c"],
        how="left",
        validate="one_to_one",
    )
    if m.d.isna().any():
        raise ValueError(f"{model}: no MIQA contact for {list(m.file[m.d.isna()])}")
    off = (m.d - m.o_c_distance).abs() > MATCH_A
    if off.any():
        raise ValueError(f"{model}: O...C distance differs for {list(m.file[off])}")
    out = m.rename(
        columns={
            "o_c_distance": "d_nbo",
            "d": "d_ours",
            "e_npi": "E_npi",
            "v_xc": "vxc",
            "v_cl": "vcl",
            "e_inter": "einter",
        }
    )[
        [
            "key",
            "file",
            "set",
            "d_nbo",
            "d_ours",
            "theta",
            "E_npi",
            "vxc",
            "vcl",
            "einter",
        ]
    ]
    out.to_csv(RESULTS / f"02_nbo_calibration/nbo_vs_miqa_{model}.csv", index=False)
    print(f"{model}: {len(out)} fragments")
