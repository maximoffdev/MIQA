"""Structures for the figure panels a, c (examples) and d (run in the miqa environment).

Reads the UMA minima and the prepared crambin model under $NPISTAR_WORK and writes to
figures/output/structures/:
- <molecule>_<trans|cis>.xyz: the lowest-energy UMA minimum of each amide isomer of
  the example molecules (comment line: isomer, ring pucker, UMA energy, O...C' distance);
- 1EJG_vxc.pdb: crambin as prepared for MIQA (hydrogens, backbone waters), B-factor
  column = -V_xc(O(i-1)...C'(i)) of the contact that residue i accepts (0 where none);
- 1EJG_contacts.cxc: ChimeraX script drawing the O(i-1)...C'(i) contacts inside the
  n->pi* geometry (d <= 3.22 A, 99-119 deg) as dashed lines coloured by -V_xc.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
from ase.io import read, write

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import OUTPUT, work

N = f"{work()}/"
OUT = f"{OUTPUT}/structures/"
EXAMPLES = {
    # panel a and the proline-ester series
    "Ac-Pro-OMe": "phase2/minima/Ac-Pro-OMe.extxyz",
    "Ac-4R-Flp-OMe": "phase2/minima/Ac-_4R_-Flp-OMe.extxyz",
    "Ac-4S-flp-OMe": "phase2/minima/Ac-_4S_-flp-OMe.extxyz",
    # Newberry amide / thioamide series
    "Ac-Pro-NMe2": "phase2/minima/Ac-Pro-NMe2.extxyz",
    "thioAc-Pro-C(S)NMe2": "phase2/minima/thioAc-Pro-C_S_NMe2.extxyz",
    # acid -> carboxylate
    "Ac-Pro-OH": "phase2/minima/Ac-Pro-OH.extxyz",
    "Ac-Pro-O(-)": "phase2/minima/Ac-Pro-O_-_.extxyz",
    # Pandey 4-substituted prolines: one substituent, both configurations
    "Ac-4R-OBzNO2-Pro-OMe": "phase2b/minima/pandey_4R-OBzNO2.extxyz",
    "Ac-4S-OBzNO2-Pro-OMe": "phase2b/minima/pandey_4S-OBzNO2.extxyz",
}
WINDOW_D, WINDOW_THETA = 3.22, (99.0, 119.0)

os.makedirs(OUT, exist_ok=True)
for name, path in EXAMPLES.items():
    frames = read(N + path, index=":")
    for isomer in ("trans", "cis"):
        candidates = [f for f in frames if f.info["isomer"] == isomer]
        if not candidates:
            raise ValueError(f"{name}: no {isomer} minimum")
        best = min(candidates, key=lambda f: f.info["energy_ev"])
        d = float(
            np.linalg.norm(
                best.positions[int(best.info["acyl_x"])]
                - best.positions[int(best.info["cterm_c"])]
            )
        )
        comment = (
            f"{name} {isomer} pucker={best.info['pucker']} "
            f"E_UMA={best.info['energy_ev']:.4f}eV d(X...C')={d:.2f}A "
            f"donor_X={best.info['acyl_x']} acceptor_C={best.info['cterm_c']} (0-based)"
        )
        best = best.copy()
        best.info = {}
        write(OUT + f"{name}_{isomer}.xyz", best, format="xyz", comment=comment)
        print(f"{name}_{isomer}.xyz: {comment}")

# crambin with -V_xc in the B-factor column
with open(N + "phase3/contacts/1EJG.csv") as handle:
    rows = list(csv.DictReader(handle))
value = {(r["chain"], int(r["resseq"])): -float(r["v_xc"]) for r in rows}
lines = []
with open(N + "phase3/prepared/1EJG.pdb") as handle:
    for line in handle:
        if line.startswith(("ATOM", "HETATM")):
            b = value.get((line[21], int(line[22:26])), 0.0)
            lines.append(f"{line[:60]}{b:6.2f}{line[66:]}")
        else:
            lines.append(line)
Path(OUT + "1EJG_vxc.pdb").write_text("".join(lines))

cxc = [
    "open 1EJG_vxc.pdb",
    "hide atoms",
    "cartoon",
    "color byattribute bfactor palette "
    "0,#D6DAE0:1.5,#7FC4C9:3,#00838F:4,#005F66 range 0,4",
]
for r in rows:
    inside = (
        float(r["d"]) <= WINDOW_D
        and WINDOW_THETA[0] <= float(r["theta"]) <= WINDOW_THETA[1]
        and abs(float(r["omega"])) > 90
    )
    if inside:
        prev, cur = int(r["resseq"]) - 1, int(r["resseq"])
        cxc.append(f"distance /{r['chain']}:{prev}@O /{r['chain']}:{cur}@C")
cxc += [
    "distance style dashes 6 radius 0.06 decimalPlaces 2",
    "label delete",
    "show :1-46@N,CA,C,O",
]
Path(OUT + "1EJG_contacts.cxc").write_text("\n".join(cxc) + "\n")
n_inside = sum(1 for c in cxc if c.startswith("distance /"))
print(
    f"1EJG_vxc.pdb, 1EJG_contacts.cxc: {len(rows)} residues, {n_inside} contacts in n->pi* geometry"
)
