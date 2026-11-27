"""Put the deposited ring substituents back onto prepared proline models.

``npistar_prepare_proteins.py`` prepares Hyp, hyp, 3-Hyp, Flp and flp as Pro and
records the deposited substituent in ``<ID>.json``. The deposited substituent picks
the carrier's hydrogen closest to it (within ``MAX_ANGLE`` of that C-H bond); the
substituent replaces that H along the same bond at its ideal length (some deposited
rings are strained, e.g. C-C-O 91 deg in 3B2C), and the residue gets its original
name back. The CIP configuration of the deposited substituent must match the residue
type, and an OH gets a staggered H pointing to the nearest acceptor O
(``hydroxyl_hydrogen``).

Writes ``<out-dir>/<ID>.pdb`` and a copy of ``<ID>.json``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from fairchem.core.calculate.protein_models import (
    BOND_LENGTH,
    RING_NEIGHBORS,
    SUBSTITUENT_NAME,
    PDBAtom,
    SubstituentRecord,
    cip_configuration,
    hydroxyl_hydrogen,
    read_pdb,
    residues,
    write_pdb,
)

MAX_ANGLE = 50.0
MIN_DISTANCE = 0.75


def restore(
    atoms: list[PDBAtom], substituents: list[SubstituentRecord]
) -> list[PDBAtom]:
    positions = np.array([a.position for a in atoms])
    by_key = {
        (atoms[r["CA"]].chain, atoms[r["CA"]].resseq, atoms[r["CA"]].icode): r
        for r in residues(atoms)
    }
    removed: set[int] = set()
    added: dict[int, list[PDBAtom]] = {}
    renamed: dict[int, str] = {}
    oxygens = np.array([a.element == "O" for a in atoms])
    for record in substituents:
        key = (record["chain"], record["resseq"], record["icode"])
        residue = by_key[key]
        carrier = record["carrier"]
        centre = positions[residue[carrier]]
        position = np.array(record["position"], dtype=float)
        hydrogens = [
            k
            for name, k in residue.items()
            if atoms[k].element == "H" and np.linalg.norm(positions[k] - centre) < 1.25
        ]
        if len(hydrogens) != 2:
            raise ValueError(f"{key}: {carrier} has {len(hydrogens)} H, expected 2")
        direction = (position - centre) / np.linalg.norm(position - centre)
        angles = [
            np.degrees(
                np.arccos(
                    np.dot(direction, (positions[h] - centre))
                    / np.linalg.norm(positions[h] - centre)
                )
            )
            for h in hydrogens
        ]
        if min(angles) > MAX_ANGLE:
            raise ValueError(f"{key}: substituent {min(angles):.0f} deg off any C-H")
        high, low = RING_NEIGHBORS[carrier]
        configuration = cip_configuration(
            centre, position, positions[residue[high]], positions[residue[low]]
        )
        if configuration != record["configuration"]:
            raise ValueError(
                f"{key} {record['resname']}: {carrier} is {configuration},"
                f" expected {record['configuration']}"
            )
        replaced = hydrogens[int(np.argmin(angles))]
        removed.add(replaced)
        element = record["element"].capitalize()
        bond = positions[replaced] - centre
        position = centre + BOND_LENGTH[element] * bond / np.linalg.norm(bond)
        template = atoms[residue[carrier]]
        new = [
            replace(
                template,
                name=SUBSTITUENT_NAME[element] + carrier[1],
                element=element,
                position=position,
            )
        ]
        if element == "O":
            own = set(residue.values())
            acceptors = positions[[k for k in np.flatnonzero(oxygens) if k not in own]]
            hydroxyl = hydroxyl_hydrogen(
                positions[residue[low]], centre, position, acceptors, positions
            )
            new.append(
                replace(
                    template, name="HO" + carrier[1], element="H", position=hydroxyl
                )
            )
        last = max(residue.values())
        added[last] = new
        for k in residue.values():
            renamed[k] = record["resname"]
    out: list[PDBAtom] = []
    new_atoms: list[int] = []
    for k, atom in enumerate(atoms):
        if k in removed:
            continue
        out.append(replace(atom, resname=renamed.get(k, atom.resname)))
        for a in added.get(k, []):
            new_atoms.append(len(out))
            out.append(replace(a, resname=renamed[k]))
    all_positions = np.array([a.position for a in out])
    for k in new_atoms:
        distances = np.linalg.norm(all_positions - all_positions[k], axis=1)
        distances[k] = np.inf
        if distances.min() < MIN_DISTANCE:
            raise ValueError(
                f"Atoms closer than {MIN_DISTANCE} A: {out[k]} {out[int(np.argmin(distances))]}"
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prepared", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for pdb in args.prepared:
        record = json.loads(pdb.with_suffix(".json").read_text())
        atoms = restore(read_pdb(pdb), record["substituents"])
        write_pdb(atoms, args.out_dir / pdb.name)
        (args.out_dir / f"{record['entry']}.json").write_text(
            json.dumps(record, indent=1)
        )
        print(
            f"{record['entry']}: {len(record['substituents'])} substituents restored,"
            f" {len(atoms)} atoms",
            flush=True,
        )


if __name__ == "__main__":
    main()
