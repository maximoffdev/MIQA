"""MIQA of every backbone O(i-1)...C'(i) contact in prepared protein models.

Reads ``<ID>.pdb`` and ``<ID>.json`` from ``npistar_prepare_proteins.py``, predicts the
whole model (protein + backbone waters) with the paper models (unconditioned charge
model, the model's total charge) and writes one row per residue i with a peptide
bond to residue i-1 in the same segment:

- geometry: d(O(i-1)...C(i)), theta = O(i-1)...C(i)=O(i), phi/psi/omega of residue i
  (omega of the bond i-1 -> i), the CG pucker of proline-type residues ('none'
  otherwise), and the pyramidalization of C(i): its signed distance
  from the CA(i)-O(i)-N(i+1) plane (OXT for C-terminal residues), positive towards
  O(i-1);
- IQA (kcal/mol): E_inter, V_cl, V_xc of the pair O(i-1), C(i), and summed between
  the donor and acceptor units of each ``GROUP_DEFINITIONS`` entry (C=O groups,
  amide units, peptide planes; NaN where residue i+1 is needed but absent) with the
  units' net charges and monopole energy; and the summed V_xc of O(i-1) and of O(i)
  with hydrogens of other residues or waters within ``HBOND_H_MAX`` A (count included);
- MIQA charges of O(i-1) and C(i), and whether residue i or i-1 ends a segment.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ase import Atoms

from fairchem.core.calculate.carbonyl_contacts import angle_deg, dihedral_deg
from fairchem.core.calculate.iqa_pipeline import (
    MIQAPipeline,
    MIQAPrediction,
    fragment_interaction,
)
from fairchem.core.calculate.paper_models import paper_checkpoints
from fairchem.core.calculate.protein_models import (
    PDBAtom,
    is_proline_ring,
    proline_pucker,
    read_pdb,
    residues,
)

KCAL_PER_EV = 23.060548
PEPTIDE_BOND_MAX = 2.0
HBOND_H_MAX = 2.6


def signed_plane_distance(
    point: np.ndarray, plane: np.ndarray, towards: np.ndarray
) -> float:
    normal = np.cross(plane[1] - plane[0], plane[2] - plane[0])
    normal /= np.linalg.norm(normal)
    distance = float(np.dot(point - plane.mean(axis=0), normal))
    side = np.sign(np.dot(towards - point, normal))
    return distance * float(side)


# donor (residue i-1 side) and acceptor (residue i side) units of the O(i-1)...C'(i)
# contact. QTAIM C=O groups carry ~ +0.3 e, O=C-N-H units ~ -0.5 e; the two peptide
# planes without their shared CA(i) are close to neutral (~ -0.1 e). For Pro the
# N substituent is CD with its H instead of H.
GROUP_DEFINITIONS = {
    "group": "C=O(i-1) / C=O(i)",
    "amide": "O=C(i-1)-N(i)-H(i) / O=C(i)-N(i+1)-H(i+1)",
    "plane": "CA(i-1)HA-C=O-N(i)-H / C=O(i)-N(i+1)H-CA(i+1)HA",
}
HALPHA = ("HA", "HA2", "HA3")


def nitrogen_substituents(residue: dict[str, int]) -> list[int]:
    if "H" in residue:
        return [residue["H"]]
    if all(n in residue for n in ("CD", "HD2", "HD3")):
        return [residue["CD"], residue["HD2"], residue["HD3"]]
    raise ValueError(f"Residue without N-H or CD-H2: {sorted(residue)}")


def group_units(
    prev: dict[str, int],
    cur: dict[str, int],
    nxt: dict[str, int] | None,
    name: str,
) -> tuple[list[int], list[int]] | None:
    """Donor and acceptor atoms of a group definition, None if residue i+1 is needed
    but missing."""
    donor = [prev["C"], prev["O"]]
    acceptor = [cur["C"], cur["O"]]
    if name == "group":
        return donor, acceptor
    if nxt is None:
        return None
    donor += [cur["N"], *nitrogen_substituents(cur)]
    acceptor += [nxt["N"], *nitrogen_substituents(nxt)]
    if name == "plane":
        donor += [prev["CA"]] + [prev[h] for h in HALPHA if h in prev]
        acceptor += [nxt["CA"]] + [nxt[h] for h in HALPHA if h in nxt]
    return donor, acceptor


def group_terms(
    pred: MIQAPrediction,
    prev: dict[str, int],
    cur: dict[str, int],
    nxt: dict[str, int] | None,
    name: str,
) -> dict[str, float]:
    """E_inter, V_cl, V_xc summed over donor x acceptor atoms (kcal/mol), the units'
    net charges and their monopole energy q_D q_A / R between the unit centroids."""
    units = group_units(prev, cur, nxt, name)
    if units is None:
        return dict.fromkeys(
            ("e_inter", "v_cl", "v_xc", "q_donor", "q_acceptor", "monopole"), np.nan
        )
    f = fragment_interaction(pred, *units)
    return {
        "e_inter": f.e_inter * KCAL_PER_EV,
        "v_cl": f.v_cl * KCAL_PER_EV,
        "v_xc": f.v_xc * KCAL_PER_EV,
        "q_donor": f.charge_a,
        "q_acceptor": f.charge_b,
        "monopole": f.monopole * KCAL_PER_EV,
    }


def hbond_v_xc(
    pred: MIQAPrediction,
    atoms: list[PDBAtom],
    positions: np.ndarray,
    oxygen: int,
    own: set[int],
) -> tuple[float, int]:
    hydrogens = [
        h
        for h in np.flatnonzero(
            np.linalg.norm(positions - positions[oxygen], axis=1) < HBOND_H_MAX
        )
        if atoms[h].element == "H" and h not in own
    ]
    return sum(pred.pair_terms(oxygen, int(h))[2] for h in hydrogens), len(hydrogens)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prepared", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    pipeline = MIQAPipeline(paper_checkpoints("unconditioned"), args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for pdb in args.prepared:
        record = json.loads(pdb.with_suffix(".json").read_text())
        atoms = read_pdb(pdb)
        positions = np.array([a.position for a in atoms])
        model = Atoms([a.element for a in atoms], positions=positions)
        pred = pipeline.predict(model, int(record["total_charge"]))
        auth_chain = {s["chain"]: s["auth_chain"] for s in record["segments"]}
        res = residues(atoms)
        rows = []
        for k in range(1, len(res)):
            prev, cur = res[k - 1], res[k]
            if not all(n in prev for n in ("CA", "C", "O")) or not all(
                n in cur for n in ("N", "CA", "C", "O")
            ):
                raise ValueError(f"{pdb.name}: incomplete backbone at residue {k}")
            if atoms[prev["C"]].chain != atoms[cur["N"]].chain:
                continue
            if np.linalg.norm(positions[prev["C"]] - positions[cur["N"]]) > (
                PEPTIDE_BOND_MAX
            ):
                raise ValueError(f"{pdb.name}: chain break inside segment at {k}")
            nxt = res[k + 1] if k + 1 < len(res) else None
            last = nxt is None or atoms[nxt["N"]].chain != atoms[cur["C"]].chain
            first = k == 1 or atoms[res[k - 2]["C"]].chain != atoms[prev["N"]].chain
            plane_third = cur["OXT"] if last else nxt["N"]  # type: ignore[index]
            o_d, c_d, c_a, o_a = prev["O"], prev["C"], cur["C"], cur["O"]
            pair = np.array(pred.pair_terms(o_d, c_a))
            units = {
                name: group_terms(pred, prev, cur, None if last else nxt, name)
                for name in GROUP_DEFINITIONS
            }
            own_prev, own_cur = set(prev.values()), set(cur.values())
            hb_d, n_hb_d = hbond_v_xc(pred, atoms, positions, o_d, own_prev)
            hb_a, n_hb_a = hbond_v_xc(pred, atoms, positions, o_a, own_cur)
            chain = atoms[cur["CA"]].chain
            rows.append(
                {
                    "entry": record["entry"],
                    "chain": chain,
                    "auth_chain": auth_chain[chain],
                    "resseq": atoms[cur["CA"]].resseq,
                    "icode": atoms[cur["CA"]].icode,
                    "resname_prev": atoms[prev["CA"]].resname,
                    "resname": atoms[cur["CA"]].resname,
                    "segment_end": int(first or last),
                    "d": float(np.linalg.norm(positions[o_d] - positions[c_a])),
                    "theta": angle_deg(positions[o_d], positions[c_a], positions[o_a]),
                    "phi": dihedral_deg(*positions[[c_d, cur["N"], cur["CA"], c_a]]),
                    "psi": dihedral_deg(
                        *positions[[cur["N"], cur["CA"], c_a, plane_third]]
                    ),
                    "omega": dihedral_deg(
                        *positions[[prev["CA"], c_d, cur["N"], cur["CA"]]]
                    ),
                    "pucker": proline_pucker(cur, positions)
                    if is_proline_ring(cur, positions)
                    else "none",
                    "pyramidalization": signed_plane_distance(
                        positions[c_a],
                        positions[[cur["CA"], o_a, plane_third]],
                        positions[o_d],
                    ),
                    "e_inter": pair[0] * KCAL_PER_EV,
                    "v_cl": pair[1] * KCAL_PER_EV,
                    "v_xc": pair[2] * KCAL_PER_EV,
                    "hbond_v_xc_o_prev": hb_d * KCAL_PER_EV,
                    "n_hbond_o_prev": n_hb_d,
                    "hbond_v_xc_o": hb_a * KCAL_PER_EV,
                    "n_hbond_o": n_hb_a,
                    "q_o_prev": pred.charges[o_d],
                    "q_c": pred.charges[c_a],
                    **{
                        f"{name}_{term}": value
                        for name, terms in units.items()
                        for term, value in terms.items()
                    },
                }
            )
        out = args.out_dir / f"{record['entry']}.csv"
        with out.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(
            f"{record['entry']}: {len(atoms)} atoms, {len(rows)} contacts", flush=True
        )


if __name__ == "__main__":
    main()
