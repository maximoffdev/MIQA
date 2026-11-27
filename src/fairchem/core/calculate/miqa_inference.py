"""MIQA predictions for PDB and XYZ files as atom, pair and group tables.

PDB files are protonated with Open Babel at a given pH (bond orders of standard
residues from its residue templates; the total charge is the sum of the formal charges
it assigns) and predicted with the unconditioned charge model. XYZ
files carry their total charge in the comment line (``charge=<int>``) and are predicted
with the total-charge-conditioned one. The prediction always covers the whole
structure; selections and groups only filter and aggregate the output.

Energies in kcal/mol, charges in e, atomic dipoles in Debye, distances in Angstrom.
Pair rows are the pairs within the subterm model's cutoff; group sums include the
point-charge tail beyond it (``MIQAPrediction.pair_terms``).

JSON output is also an IQA Viewer molecule file (``viewer_molecule``): the viewer's
fields in its units (Hartree, e*Bohr), next to the record lists.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING, Literal

import numpy as np
from ase import Atoms
from ase.io import read
from openbabel import openbabel as ob

from fairchem.core.calculate.iqa_pipeline import (
    DEBYE_PER_AU,
    KCAL_PER_EV,
    MIQAPrediction,
    fragment_interaction,
)
from fairchem.core.calculate.protein_models import read_pdb as read_pdb_atoms
from fairchem.core.datasets.iqa_pkl_dataset import Ht_to_eV

if TYPE_CHECKING:
    from pathlib import Path

ChargeModel = Literal["conditioned", "unconditioned"]
OutputFormat = Literal["csv", "json"]
Record = dict[str, str | int | float | None]
CHARGE_MODEL_BY_SUFFIX: dict[str, ChargeModel] = {
    ".pdb": "unconditioned",
    ".xyz": "conditioned",
}
ATOM_TERMS = ("e_intra", "kinetic", "vne_aa", "vee_c_aa", "vee_x_aa")
RESIDUE_ITEM = re.compile(
    r"^(?P<chain>[^:@]*):(?P<first>\d+)(?P<icode>[A-Za-z]?)"
    r"(?:-(?P<last>\d+))?(?:@(?P<names>.+))?$"
)
INDEX_ITEM = re.compile(r"^(?P<first>\d+)(?:-(?P<last>\d+))?$")


@dataclass(frozen=True)
class AtomLabel:
    """Residue fields are empty (resseq None) for XYZ input."""

    element: str
    chain: str
    resname: str
    resseq: int | None
    icode: str
    name: str

    @property
    def residue(self) -> str:
        return f"{self.chain}:{self.resname}{self.resseq}{self.icode}"

    def label(self, index: int) -> str:
        if self.resseq is None:
            return f"{self.element}{index}"
        return f"{self.residue}@{self.name}"


@dataclass(frozen=True)
class Structure:
    name: str
    atoms: Atoms
    total_charge: int
    labels: list[AtomLabel]
    charge_model: ChargeModel


def read_xyz(path: Path) -> Structure:
    """Single-frame XYZ with ``charge=<int>`` in the comment line."""
    frames = read(path, index=":", format="extxyz")
    if len(frames) != 1:
        raise ValueError(f"{path}: expected one structure, found {len(frames)}")
    atoms = frames[0]
    charge = atoms.info.get("charge")
    if not isinstance(charge, (int, np.integer)) or isinstance(charge, bool):
        raise ValueError(
            f"{path}: the comment line needs the integer total charge as charge=<int>, "
            f"got {charge!r}"
        )
    labels = [
        AtomLabel(symbol, "", "", None, "", f"{symbol}{i}")
        for i, symbol in enumerate(atoms.get_chemical_symbols())
    ]
    return Structure(
        path.stem,
        Atoms(atoms.numbers, atoms.positions),
        int(charge),
        labels,
        "conditioned",
    )


def check_single_conformation(path: Path) -> None:
    """Open Babel keeps every alternate location and reads only the first model."""
    lines = path.read_text().splitlines()
    altlocs = {
        line[16]
        for line in lines
        if line.startswith(("ATOM", "HETATM")) and line[16] != " "
    }
    if altlocs:
        raise ValueError(f"{path}: alternate locations {sorted(altlocs)}; keep one")
    if sum(line.startswith("MODEL") for line in lines) > 1:
        raise ValueError(f"{path}: several models; keep one")


def input_labels(path: Path, mol: ob.OBMol) -> list[AtomLabel]:
    """Labels of the atoms as written in the PDB file (Open Babel renames some, e.g. O
    and OXT); raises unless Open Babel read the same atoms in the same order."""
    pdb_atoms = read_pdb_atoms(path)
    ob_atoms = list(ob.OBMolAtomIter(mol))
    if len(ob_atoms) != len(pdb_atoms):
        raise ValueError(
            f"{path}: Open Babel read {len(ob_atoms)} of {len(pdb_atoms)} atoms"
        )
    labels = []
    for pdb_atom, ob_atom in zip(pdb_atoms, ob_atoms, strict=True):
        if not pdb_atom.element:
            raise ValueError(f"{path}: no element (columns 77-78) for {pdb_atom}")
        ob_position = np.array([ob_atom.GetX(), ob_atom.GetY(), ob_atom.GetZ()])
        if (
            ob.GetSymbol(ob_atom.GetAtomicNum()) != pdb_atom.element
            or np.abs(ob_position - pdb_atom.position).max() > 1e-3
        ):
            raise ValueError(f"{path}: Open Babel changed atom {pdb_atom}")
        labels.append(
            AtomLabel(
                pdb_atom.element,
                pdb_atom.chain.strip(),
                pdb_atom.resname,
                pdb_atom.resseq,
                pdb_atom.icode,
                pdb_atom.name,
            )
        )
    return labels


def added_hydrogen_labels(mol: ob.OBMol, labels: list[AtomLabel]) -> list[AtomLabel]:
    """Hydrogens Open Babel appended after ``labels``: residue of the bonded atom, name
    H + its name, numbered if it carries several (``HCB1``, ``HCB2``)."""
    parents = [
        next(ob.OBAtomAtomIter(mol.GetAtom(idx))).GetIdx() - 1
        for idx in range(len(labels) + 1, mol.NumAtoms() + 1)
    ]
    counts = Counter(parents)
    seen: Counter[int] = Counter()
    added = []
    for parent in parents:
        seen[parent] += 1
        p = labels[parent]
        suffix = str(seen[parent]) if counts[parent] > 1 else ""
        added.append(
            AtomLabel("H", p.chain, p.resname, p.resseq, p.icode, f"H{p.name}{suffix}")
        )
    return added


def assign_template_bond_orders(mol: ob.OBMol, labels: list[AtomLabel]) -> None:
    """Bond orders inside standard residues from Open Babel's residue templates, since
    its geometric perception misassigns distorted side chains (e.g. a C=C in Glu);
    C-terminal C-OXT single. Other residues keep the perceived orders."""
    templates = ob.OBResidueData()
    for bond in ob.OBMolBondIter(mol):
        a = labels[bond.GetBeginAtomIdx() - 1]
        b = labels[bond.GetEndAtomIdx() - 1]
        if a.residue != b.residue or not templates.SetResName(a.resname):
            continue
        order = 1 if "OXT" in (a.name, b.name) else templates.LookupBO(a.name, b.name)
        if order:
            bond.SetBondOrder(order)
    for atom in ob.OBMolAtomIter(mol):
        ob.OBAtomAssignTypicalImplicitHydrogens(atom)


def read_pdb(path: Path, ph: float | None, charge: int | None) -> Structure:
    """PDB protonated by Open Babel at ``ph`` (the file must not contain hydrogens),
    or, with ``ph=None``, taken as is with the given total ``charge``."""
    check_single_conformation(path)
    conversion = ob.OBConversion()
    conversion.SetInFormat("pdb")
    mol = ob.OBMol()
    if not conversion.ReadFile(mol, str(path)):
        raise ValueError(f"Open Babel could not read {path}")
    labels = input_labels(path, mol)
    has_hydrogens = any(label.element == "H" for label in labels)
    if ph is None:
        if charge is None or not has_hydrogens:
            raise ValueError(
                f"{path}: without protonation the file must contain hydrogens and the "
                "total charge must be given"
            )
        total_charge = charge
    else:
        if charge is not None:
            raise ValueError("The total charge follows from the protonation; omit it")
        if has_hydrogens:
            raise ValueError(
                f"{path} already contains hydrogens; predict it without protonation "
                "and give its total charge"
            )
        assign_template_bond_orders(mol, labels)
        if not mol.AddHydrogens(False, True, ph):
            raise ValueError(f"Open Babel could not protonate {path}")
        total_charge = sum(a.GetFormalCharge() for a in ob.OBMolAtomIter(mol))
        labels += added_hydrogen_labels(mol, labels)
    positions = [[a.GetX(), a.GetY(), a.GetZ()] for a in ob.OBMolAtomIter(mol)]
    atoms = Atoms([label.element for label in labels], positions=positions)
    return Structure(path.stem, atoms, total_charge, labels, "unconditioned")


def read_structure(path: Path, ph: float | None, charge: int | None) -> Structure:
    suffix = path.suffix.lower()
    if suffix == ".pdb":
        return read_pdb(path, ph, charge)
    if suffix == ".xyz":
        if charge is not None:
            raise ValueError(
                f"{path}: the total charge of XYZ input is read from the file"
            )
        return read_xyz(path)
    raise ValueError(f"Unsupported file type {path}; use .pdb or .xyz")


def select(spec: str, labels: list[AtomLabel]) -> list[int]:
    """Sorted atom indices of a comma-separated selection. Items: ``5``, ``0-5`` (0-based
    atom indices, inclusive range); ``A:75``, ``A:75-77`` (whole residues as
    chain:resseq[icode]; empty chain ``:75``); ``A:75@C+O`` (named atoms of residues).
    Every item must match."""
    chosen: set[int] = set()
    for item in (s.strip() for s in spec.split(",")):
        index_match = INDEX_ITEM.match(item)
        residue_match = RESIDUE_ITEM.match(item)
        if index_match:
            first = int(index_match["first"])
            last = int(index_match["last"] or first)
            if not first <= last < len(labels):
                raise ValueError(f"Atom range {item!r} outside 0-{len(labels) - 1}")
            matched = set(range(first, last + 1))
        elif residue_match:
            first = int(residue_match["first"])
            last = int(residue_match["last"] or first)
            names = (
                residue_match["names"].split("+") if residue_match["names"] else None
            )
            matched = {
                i
                for i, a in enumerate(labels)
                if a.resseq is not None
                and a.chain == residue_match["chain"]
                and first <= a.resseq <= last
                and (residue_match["last"] or a.icode == residue_match["icode"])
                and (names is None or a.name in names)
            }
            found = {labels[i].name for i in matched}
            if names and set(names) - found:
                raise ValueError(
                    f"{item!r}: no atoms named {sorted(set(names) - found)}"
                )
        else:
            raise ValueError(f"Cannot parse selection item {item!r}")
        if not matched:
            raise ValueError(f"Selection item {item!r} matches no atom")
        chosen |= matched
    return sorted(chosen)


def atom_records(
    structure: Structure, pred: MIQAPrediction, atoms: list[int]
) -> list[Record]:
    records: list[Record] = []
    for i in atoms:
        a = structure.labels[i]
        dipole = pred.atomic_dipoles[i]
        records.append(
            {
                "record": "atom",
                "a": a.label(i),
                "index": i,
                "element": a.element,
                "chain": a.chain,
                "resname": a.resname,
                "resseq": a.resseq,
                "icode": a.icode,
                "name": a.name,
                "x": float(pred.positions[i, 0]),
                "y": float(pred.positions[i, 1]),
                "z": float(pred.positions[i, 2]),
                "charge": float(pred.charges[i]),
                "dipole_x": float(dipole[0]),
                "dipole_y": float(dipole[1]),
                "dipole_z": float(dipole[2]),
                "dipole": float(np.linalg.norm(dipole)),
            }
            | {t: float(getattr(pred, t)[i]) * KCAL_PER_EV for t in ATOM_TERMS}
        )
    return records


def pair_records(
    structure: Structure, pred: MIQAPrediction, atoms: list[int]
) -> list[Record]:
    keep = np.zeros(len(structure.labels), dtype=bool)
    keep[atoms] = True
    rows = np.flatnonzero(keep[pred.pairs[:, 0]] & keep[pred.pairs[:, 1]])
    labels = structure.labels
    return [
        {
            "record": "pair",
            "a": labels[i].label(i),
            "b": labels[j].label(j),
            "index_a": i,
            "index_b": j,
            "distance": float(pred.distances[k]),
            "e_inter": float(pred.e_inter[k]) * KCAL_PER_EV,
            "v_cl": float(pred.v_cl[k]) * KCAL_PER_EV,
            "v_xc": float(pred.v_xc[k]) * KCAL_PER_EV,
        }
        for k, (i, j) in ((k, map(int, pred.pairs[k])) for k in rows)
    ]


def group_records(pred: MIQAPrediction, groups: dict[str, list[int]]) -> list[Record]:
    """Per group: size, net charge, summed atomic terms and the interaction of its atoms
    with each other; per pair of disjoint groups: their interaction (overlapping groups,
    e.g. a C=O inside an amide unit, have none and get no row)."""
    records: list[Record] = []
    for name, atoms in groups.items():
        internal = np.sum(
            [pred.pair_terms(i, j) for i, j in combinations(atoms, 2)] or [[0.0] * 3],
            axis=0,
        )
        records.append(
            {
                "record": "group",
                "a": name,
                "n_atoms": len(atoms),
                "charge": float(pred.charges[atoms].sum()),
            }
            | {
                t: float(getattr(pred, t)[atoms].sum()) * KCAL_PER_EV
                for t in ATOM_TERMS
            }
            | {
                "e_inter": float(internal[0]) * KCAL_PER_EV,
                "v_cl": float(internal[1]) * KCAL_PER_EV,
                "v_xc": float(internal[2]) * KCAL_PER_EV,
            }
        )
    for (name_a, a), (name_b, b) in combinations(groups.items(), 2):
        if set(a) & set(b):
            continue
        f = fragment_interaction(pred, a, b)
        records.append(
            {
                "record": "group_pair",
                "a": name_a,
                "b": name_b,
                "charge_a": f.charge_a,
                "charge_b": f.charge_b,
                "e_inter": f.e_inter * KCAL_PER_EV,
                "v_cl": f.v_cl * KCAL_PER_EV,
                "v_xc": f.v_xc * KCAL_PER_EV,
            }
        )
    return records


def prediction_records(
    structure: Structure,
    pred: MIQAPrediction,
    selection: list[int] | None,
    groups: dict[str, list[int]],
) -> list[Record]:
    atoms = list(range(len(structure.labels))) if selection is None else selection
    summary: Record = {
        "record": "structure",
        "a": structure.name,
        "n_atoms": len(structure.labels),
        "charge": structure.total_charge,
        "charge_model": structure.charge_model,
    }
    return (
        [summary]
        + atom_records(structure, pred, atoms)
        + pair_records(structure, pred, atoms)
        + group_records(pred, groups)
    )


def viewer_molecule(structure: Structure, pred: MIQAPrediction) -> dict:
    """The whole structure in the molecule-file format of the IQA Viewer
    (https://iqa-viewer-lemon.vercel.app/), independent of any selection.

    Energies in Hartree, dipoles in e*Bohr, positions and distances in Angstrom.
    ``edges`` are the pairs within the subterm model's cutoff, once each (src < dst),
    with the half pair energy E_inter(A,B)/2 per directed edge; ``E_IQA_A`` is the
    atomic total E_intra(A) + sum_B E_inter(A,B)/2 over these pairs, so the viewer's
    E_intra = E_IQA_A - sum of the atom's edge values is ``e_intra`` exactly.
    """
    ev_per_hartree = Ht_to_eV(1.0)
    half_inter = pred.e_inter / 2
    e_iqa = pred.e_intra.copy()
    np.add.at(e_iqa, pred.pairs[:, 0], half_inter)
    np.add.at(e_iqa, pred.pairs[:, 1], half_inter)
    dipoles = pred.atomic_dipoles / DEBYE_PER_AU
    return {
        "name": structure.name,
        "formula": structure.atoms.get_chemical_formula("hill"),
        "atomCount": len(structure.labels),
        "pos": pred.positions.tolist(),
        "atomic_numbers": [int(z) for z in pred.atomic_numbers],
        "E_IQA_A": (e_iqa / ev_per_hartree).tolist(),
        "q_A": pred.charges.tolist(),
        "Mu_A": dipoles.tolist(),
        "Mu_A_mag": np.linalg.norm(dipoles, axis=1).tolist(),
        "edges": [
            {
                "src": int(i),
                "dst": int(j),
                "E_inter": float(e) / ev_per_hartree,
                "distance": float(d),
            }
            for (i, j), e, d in zip(pred.pairs, half_inter, pred.distances)
        ],
    }


def write_records(
    records: list[Record],
    path: Path,
    fmt: OutputFormat,
    molecule: dict | None = None,
) -> None:
    """CSV: one row per record, the ``record`` column tells structure, atom, pair, group
    and group_pair rows apart. JSON: the records grouped by kind, after the fields of
    ``molecule`` (``viewer_molecule``) if given, so that the IQA Viewer reads the
    file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "csv":
        columns = list(
            dict.fromkeys(["record", "a", "b", *(k for r in records for k in r)])
        )
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)
        return
    by_kind: dict[str, list[Record]] = {}
    for r in records:
        by_kind.setdefault(str(r["record"]), []).append(
            {k: v for k, v in r.items() if k != "record"}
        )
    path.write_text(json.dumps((molecule or {}) | by_kind, indent=1))
