"""NBO n->pi* energies of the Bartlett 2013 fragments at the MIQA level of theory
(run in the prep environment, python -I).

Reads the Gaussian 16 logs of the inputs in data/nbo/m062x_inputs/ (M06-2X/jun-cc-pVDZ,
NBO 3.1, E(2) threshold 0.01 kcal/mol) from $NPISTAR_WORK/nbo_m062x/gaussian/. Per
fragment, E(n->pi*) is the E(2) of every lone pair of the Asn side-chain O into the
pi* (BD*(2)) of the partner C=O, summed over the lone pairs, as in Bartlett et al. 2013.
The O...C pair is the one at the O...C distance of data/nbo/bartlett2013_geometry.csv
(within 0.01 A). Writes data/nbo/nbo_e2_m062x.csv; atom indices are 0-based, in the
order of the inputs and of data/nbo/bartlett2013_fragments/*.xyz.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import DATA, work

MATCH_A = 0.01
NBO = r"(\S+)\s*\(\s*(\d+)\)\s*([A-Z][a-z]?)\s*(\d+)(?:\s*-\s*([A-Z][a-z]?)\s*(\d+))?"
E2_LINE = re.compile(
    rf"^\s*\d+\.\s+{NBO}\s*/\s*\d+\.\s+{NBO}\s+(-?\d+\.\d+)\s+\S+\s+\S+\s*$"
)
ATOM_LINE = re.compile(
    r"^\s+\d+\s+\d+\s+\d+\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$",
    re.MULTILINE,
)


def final_positions(text: str) -> np.ndarray:
    block = text.rsplit("Standard orientation:", 1)[1].split(
        "Rotational constants", maxsplit=1
    )[0]
    return np.array(ATOM_LINE.findall(block), dtype=float)


def n_to_pi_star(text: str) -> dict[tuple[int, int], float]:
    """Summed E(2) LP(O) -> BD*(2)(C=O) per (O, C), 1-based, O outside that C=O."""
    table = text.rsplit("Second Order Perturbation Theory Analysis", 1)[1]
    table = table.split("Natural Bond Orbitals (Summary)")[0]
    sums: dict[tuple[int, int], float] = {}
    for line in table.splitlines():
        m = E2_LINE.match(line)
        if m is None:
            continue
        kind, _, element, atom, _, _, acc, acc_n, el1, at1, el2, at2, e2 = m.groups()
        if (kind, element, acc, acc_n) != ("LP", "O", "BD*", "2") or {el1, el2} != {
            "C",
            "O",
        }:
            continue
        c, o = (int(at1), int(at2)) if el1 == "C" else (int(at2), int(at1))
        if int(atom) in (c, o):
            continue
        sums[(int(atom), c)] = sums.get((int(atom), c), 0.0) + float(e2)
    return sums


fragments = pd.read_csv(DATA / "nbo/bartlett2013_geometry.csv")
logs = sorted((work() / "nbo_m062x/gaussian").glob("*.log"))
inputs = {p.stem for p in (DATA / "nbo/m062x_inputs").glob("*.gjf")}
if {p.stem for p in logs} != inputs:
    raise ValueError(
        f"logs and inputs differ: {sorted({p.stem for p in logs} ^ inputs)}"
    )
rows = []
for log in logs:
    text = log.read_text()
    if text.count("Normal termination") != 2:
        raise ValueError(f"{log}: expected two normally terminated steps")
    pdb_chain, asn = log.stem.split("_")[0], int(log.stem.split("_")[1])
    frag = fragments[
        (fragments.pdb_id.str.upper() == pdb_chain[:4].upper())
        & (fragments.asn_id == asn)
    ]
    if len(frag) != 1:
        raise ValueError(f"{log.stem}: {len(frag)} rows in bartlett2013_fragments.csv")
    frag = frag.iloc[0]
    pos = final_positions(text)
    sums = n_to_pi_star(text)
    distance = {k: float(np.linalg.norm(pos[k[0] - 1] - pos[k[1] - 1])) for k in sums}
    pair = min(distance, key=lambda k: abs(distance[k] - frag.o_c_distance))
    if abs(distance[pair] - frag.o_c_distance) > MATCH_A:
        raise ValueError(
            f"{log.stem}: closest n->pi* pair at {distance[pair]:.3f} A, "
            f"sheet {frag.o_c_distance:.3f} A"
        )
    rows.append(
        {
            "file": log.stem,
            "key": frag.key,
            "set": frag.set,
            "o_c_distance": distance[pair],
            "donor_o": pair[0] - 1,
            "acceptor_c": pair[1] - 1,
            "e_npi": round(sums[pair], 2),
        }
    )
out = pd.DataFrame(rows)
out.to_csv(DATA / "nbo/nbo_e2_m062x.csv", index=False)
print(f"{len(out)} fragments; without NBO: {sorted(set(fragments.key) - set(out.key))}")
