"""Starting conformers of N-acyl amino acid models with the acyl amide trans and cis.

Runs in the structure-prep env (RDKit; not ``conda_maxi``)::

    /data/horse/ws/maho053h-iqa-training/conda_npistar/bin/python \\
        src/fairchem/core/scripts/npistar_build_conformers.py \\
        --molecules .../curated/phase2_molecules.csv --out .../phase2/start

``--molecules`` is a CSV with name, smiles_template (stereocentres as atom maps),
total_charge and cip ("map:label;..."). The stereoisomer whose CIP labels match is
built. Each embedded conformer is written twice, with the acyl amide dihedral
CH3-C(=X)-N-CA set to 180 (trans) and 0 (cis) and relaxed by MMFF with that
dihedral fixed. Output: ``<out>/<name>.extxyz`` with the indices of the acyl
methyl, acyl C and X, N, CA and the C-terminal C, X and its O/N neighbour Y in ``atoms.info``.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem, rdCIPLabeler
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers

BACKBONE = Chem.MolFromSmarts("[CH3][CX3](=[O,S])[NX3][CX4][CX3](=[O,S])[O,N]")
BACKBONE_KEYS = (
    "methyl",
    "acyl_c",
    "acyl_x",
    "n",
    "ca",
    "cterm_c",
    "cterm_x",
    "cterm_y",
)


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", name)


def stereoisomer(template: str, cip: dict[int, str]) -> Chem.Mol:
    mol = Chem.MolFromSmiles(template)
    if mol is None:
        raise ValueError(f"Invalid SMILES {template}")
    matches = []
    for isomer in EnumerateStereoisomers(mol):
        rdCIPLabeler.AssignCIPLabels(isomer)
        labels = {
            atom.GetAtomMapNum(): atom.GetProp("_CIPCode")
            for atom in isomer.GetAtoms()
            if atom.GetAtomMapNum() and atom.HasProp("_CIPCode")
        }
        if labels == cip:
            matches.append(isomer)
    if len(matches) != 1:
        raise ValueError(f"{len(matches)} stereoisomers of {template} match {cip}")
    isomer = matches[0]
    for atom in isomer.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.AddHs(Chem.MolFromSmiles(Chem.MolToSmiles(isomer)))


def write_frames(
    mol: Chem.Mol, conf_ids: list[int], info: dict[str, str | int], path: Path
) -> int:
    match = mol.GetSubstructMatches(BACKBONE)
    if len(match) != 1:
        raise ValueError(f"{info['name']}: {len(match)} acyl backbone matches")
    idx = dict(zip(BACKBONE_KEYS, match[0], strict=True))
    torsion = (idx["methyl"], idx["acyl_c"], idx["n"], idx["ca"])
    props = AllChem.MMFFGetMoleculeProperties(mol)
    if props is None:
        raise ValueError(f"{info['name']}: no MMFF parameters")
    n_frames = 0
    with path.open("w") as handle:
        for conf_id in conf_ids:
            for omega, isomer in ((180.0, "trans"), (0.0, "cis")):
                work = Chem.Mol(mol, confId=conf_id)
                conf = work.GetConformer()
                Chem.rdMolTransforms.SetDihedralDeg(conf, *torsion, omega)
                field = AllChem.MMFFGetMoleculeForceField(work, props)
                field.MMFFAddTorsionConstraint(*torsion, False, omega, omega, 1e4)
                field.Minimize(maxIts=500)
                header = " ".join(
                    [f"{k}={v}" for k, v in info.items()]
                    + [f"{k}={v}" for k, v in idx.items()]
                    + [f"start_isomer={isomer}", f"conf={conf_id}"]
                )
                handle.write(f"{work.GetNumAtoms()}\n{header}\n")
                for atom, pos in zip(work.GetAtoms(), conf.GetPositions(), strict=True):
                    handle.write(
                        f"{atom.GetSymbol()} {pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}\n"
                    )
                n_frames += 1
    return n_frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--molecules", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-conformers", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    with args.molecules.open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        cip = {
            int(key): label
            for key, label in (
                item.split(":") for item in row["cip"].split(";") if item
            )
        }
        mol = stereoisomer(row["smiles_template"], cip)
        params = AllChem.ETKDGv3()
        params.randomSeed = args.seed
        params.pruneRmsThresh = 0.3
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, args.n_conformers, params))
        if not conf_ids:
            raise RuntimeError(f"{row['name']}: embedding failed")
        info: dict[str, str | int] = {
            "name": safe_name(row["name"]),
            "charge": int(row["total_charge"]),
        }
        n = write_frames(
            mol, conf_ids, info, args.out / f"{safe_name(row['name'])}.extxyz"
        )
        print(f"{row['name']}: {Chem.MolToSmiles(Chem.RemoveHs(mol))} {n} frames")


if __name__ == "__main__":
    main()
