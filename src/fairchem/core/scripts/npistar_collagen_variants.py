"""(Xaa-Yaa-Gly)n collagen variants built on one crystal triple helix, relaxed with UMA.

No crystal structure exists for Flp/Clp collagens, so every variant is built from
the same template: the restored POG helix of 3B0S (chains A-C, (Gly-Pro-Hyp)9; output
of ``npistar_restore_substituents.py``). Ring residues after Gly are Xaa, the others
Yaa. In each ring the CG pucker is set (CG mirrored if needed) and the CB, CG, CD
substituents are rebuilt for the variant's residue (``CODES``); waters are removed
and the termini neutralized (NH2, COOH), giving a neutral model.

The model is relaxed with UMA-s-1p1 (omol, LBFGS). Bulky substituents can start in
clashes with the neighbouring strand (e.g. 4S-OH at an endo Xaa, 1.1 A from an HA);
afterwards the bonds must equal the intended ones (``intended_bonds``). Each
(Xaa pucker, Yaa pucker) combination is a separate run, so the lowest-energy
combination can be chosen per variant.

Writes ``<out-dir>/<variant>_X<pucker>_Y<pucker>.pdb`` and ``.json`` (energy,
convergence, puckers that changed during the relaxation) for
``npistar_protein_contacts.py``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.optimize import LBFGS

from fairchem.core import FAIRChemCalculator
from fairchem.core.calculate.carbonyl_contacts import covalent_bonds
from fairchem.core.calculate.paper_models import uma_unit
from fairchem.core.calculate.protein_models import (
    HYDROXYL_OH,
    PDBAtom,
    RingSubstituent,
    is_proline_ring,
    place_atom,
    proline_pucker,
    read_pdb,
    rebuild_ring,
    residues,
    set_pucker,
    write_pdb,
)

# one-letter codes as in Shoulders & Raines 2009 (lower case: 4S); 4CR/4CS are local
# residue names for the chloroprolines
CODES: dict[str, tuple[str, RingSubstituent | None]] = {
    "P": ("PRO", None),
    "O": ("HYP", RingSubstituent("CG", "O", "R")),
    "o": ("HZP", RingSubstituent("CG", "O", "S")),
    "F": ("FP9", RingSubstituent("CG", "F", "R")),
    "f": ("4FB", RingSubstituent("CG", "F", "S")),
    "C": ("4CR", RingSubstituent("CG", "Cl", "R")),
    "c": ("4CS", RingSubstituent("CG", "Cl", "S")),
}


def ring_roles(atoms: list[PDBAtom], res: list[dict[str, int]]) -> list[str]:
    """'X', 'Y' or 'G' per residue of a (Gly-Xaa-Yaa)n template."""
    positions = np.array([a.position for a in atoms])
    roles = []
    for k, r in enumerate(res):
        name = atoms[r["CA"]].resname
        if name == "GLY":
            roles.append("G")
            continue
        if not is_proline_ring(r, positions) or k == 0:
            raise ValueError(f"Template residue {k} ({name}) is not a Pro-type ring")
        roles.append("X" if roles[-1] == "G" else "Y")
        if roles[-1] == "Y" and roles[-2] != "X":
            raise ValueError(f"Template residue {k} breaks the Gly-Xaa-Yaa repeat")
    return roles


def build(
    template: list[PDBAtom], variant: str, puckers: dict[str, str]
) -> list[PDBAtom]:
    atoms = [a for a in template if a.resname != "HOH"]
    positions = np.array([a.position for a in atoms])
    res = residues(atoms)
    roles = ring_roles(atoms, res)
    codes = {"X": variant[0], "Y": variant[1]}
    out: list[PDBAtom] = []
    for k, (r, role) in enumerate(zip(res, roles, strict=True)):
        chain = atoms[r["CA"]].chain
        first = k == 0 or atoms[res[k - 1]["CA"]].chain != chain
        last = k == len(res) - 1 or atoms[res[k + 1]["CA"]].chain != chain
        if role == "G":
            new = [replace(atoms[i], position=positions[i]) for i in sorted(r.values())]
        else:
            resname, substituent = CODES[codes[role]]
            ring = set_pucker(r, positions, puckers[role])
            new = rebuild_ring(atoms, ring, r, resname, substituent)
        if first:
            if not any(a.name == "H3" for a in new):
                raise ValueError(f"N-terminal residue {k} has no H3")
            new = [a for a in new if a.name != "H3"]
        if last:
            o, c, oxt = (next(a for a in new if a.name == n) for n in ("O", "C", "OXT"))
            hxt = place_atom(
                o.position, c.position, oxt.position, HYDROXYL_OH, 107.0, 0.0
            )
            new.append(replace(oxt, name="HXT", element="H", position=hxt))
        out += new
    return out


def intended_bonds(
    atoms: list[PDBAtom], numbers: np.ndarray, positions: np.ndarray
) -> tuple[np.ndarray, int]:
    """Distance bonds of the built model without those between residues other than
    peptide C-N (start-geometry clashes), and the number of such clashes."""
    bonds = covalent_bonds(numbers, positions)
    clashes = 0
    for i, j in np.argwhere(np.triu(bonds)):
        a, b = atoms[i], atoms[j]
        if (a.chain, a.resseq) != (b.chain, b.resseq) and {a.name, b.name} != {
            "C",
            "N",
        }:
            bonds[i, j] = bonds[j, i] = False
            clashes += 1
    return bonds, clashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--chains", nargs="+", required=True)
    parser.add_argument("--variant", required=True, help="Xaa and Yaa codes, e.g. PF")
    parser.add_argument("--x-pucker", choices=["endo", "exo"], required=True)
    parser.add_argument("--y-pucker", choices=["endo", "exo"], required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fmax", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--merge-mole", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if len(args.variant) != 2 or not set(args.variant) <= set(CODES):
        raise ValueError(f"--variant must be two of {''.join(CODES)}")

    template = [a for a in read_pdb(args.template) if a.chain in args.chains]
    puckers = {"X": args.x_pucker, "Y": args.y_pucker}
    atoms = build(template, args.variant, puckers)
    name = f"{args.variant}G_X{args.x_pucker}_Y{args.y_pucker}"
    numbers = Atoms([a.element for a in atoms]).numbers
    model = Atoms(numbers, positions=np.array([a.position for a in atoms]))
    model.info.update(charge=0, spin=1)
    bonds, clashes = intended_bonds(atoms, model.numbers, model.positions)

    model.calc = FAIRChemCalculator(
        uma_unit(args.merge_mole, args.device), task_name="omol"
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    opt = LBFGS(model, logfile=str(args.out_dir / f"{name}.opt.log"))
    opt.run(fmax=args.fmax, steps=args.steps)
    fmax = float(np.linalg.norm(model.get_forces(), axis=1).max())
    changed = np.argwhere(covalent_bonds(model.numbers, model.positions) != bonds)
    if len(changed):
        raise ValueError(
            f"{name}: bonds changed during relaxation, e.g. atoms {changed[0].tolist()}"
        )

    relaxed = [
        replace(a, position=p) for a, p in zip(atoms, model.positions, strict=True)
    ]
    res = residues(relaxed)
    roles = ring_roles(relaxed, res)
    final = [
        proline_pucker(r, model.positions) == puckers[role]
        for r, role in zip(res, roles, strict=True)
        if role != "G"
    ]
    write_pdb(relaxed, args.out_dir / f"{name}.pdb")
    record = {
        "entry": name,
        "variant": f"{args.variant}G",
        "x_pucker": args.x_pucker,
        "y_pucker": args.y_pucker,
        "total_charge": 0,
        "n_atoms": len(relaxed),
        "energy_ev": float(model.get_potential_energy()),
        "fmax": fmax,
        "converged": fmax <= args.fmax,
        "steps": opt.nsteps,
        "n_rings": len(final),
        "n_pucker_changed": final.count(False),
        "n_start_clashes": clashes,
        "segments": [{"chain": c, "auth_chain": c} for c in args.chains],
    }
    (args.out_dir / f"{name}.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
