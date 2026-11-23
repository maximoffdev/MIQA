"""Protonated, MIQA-ready protein models from sub-Å mmCIF files.

Runs in the structure-prep env (gemmi, PDBFixer, OpenMM; not ``conda_maxi``)::

    /data/horse/ws/maho053h-iqa-training/conda_npistar/bin/python \\
        src/fairchem/core/scripts/npistar_prepare_proteins.py \\
        --cif .../pdb_subA/cif/1EJG.cif.gz --out .../phase3/prepared

Per entry: first model, protein chains only, altloc A (for substituted prolines
the most occupied conformer that carries the substituent), deposited H removed, chains
split at backbone breaks (C-N > 2 A, the new termini are charged and flagged;
segments shorter than 3 residues are dropped),
non-standard residues mapped to their parents (e.g. MSE -> MET), missing side-chain
atoms added (missing residues are not built), waters kept if their O is within
3.5 A of a backbone N or O and clashes with nothing (``backbone_waters``), hydrogens
added at pH 7; hydrogens and added heavy atoms minimized with Amber14/TIP3P
(deposited heavy atoms fixed). Raises if two atoms end up closer than 0.75 A. The total charge comes from the Amber14/TIP3P charges.

Substituted prolines (``SUBSTITUTED_PROLINES``: Hyp, hyp, 3-Hyp, Flp, flp) are
prepared as Pro; their deposited ring substituent is stored in the JSON, and
``npistar_restore_substituents.py`` (conda_maxi) puts it back in place of the ring H.

Output: ``<out>/<ID>.pdb`` (protonated model) and ``<out>/<ID>.json`` (total
charge, segment list, stripped substituents). Raises if an element outside
H/C/N/O/S remains.
"""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import dataclass
from pathlib import Path

import gemmi
import numpy as np
import openmm
from openmm import LangevinIntegrator, LocalEnergyMinimizer, NonbondedForce, app, unit
from pdbfixer import PDBFixer
from scipy.spatial import cKDTree

ALLOWED_ELEMENTS = {"H", "C", "N", "O", "S"}
PEPTIDE_BOND_MAX = 2.0
BACKBONE_WATER_MAX = 3.5
WATER_CLASH = 2.4
MIN_DISTANCE = 0.75
MIN_SEGMENT = 3


@dataclass(frozen=True)
class SubstitutedProline:
    """Ring carbon (after renaming) and deposited name of the substituent, with the
    CIP configuration of the carrier; ``renames`` maps non-standard ring atom names."""

    carrier: str
    atom: str
    configuration: str
    renames: tuple[tuple[str, str], ...] = ()


SUBSTITUTED_PROLINES = {
    "HYP": SubstitutedProline("CG", "OD1", "R"),
    "HZP": SubstitutedProline("CG", "OD1", "S"),
    "FP9": SubstitutedProline("CG", "FD", "R"),
    "4FB": SubstitutedProline(
        "CG", "FGX", "S", (("CBX", "CB"), ("CGX", "CG"), ("CDX", "CD"))
    ),
    "HY3": SubstitutedProline(
        "CB", "O2", "S", (("C3", "CB"), ("C4", "CG"), ("C5", "CD"))
    ),
}


def split_at_breaks(
    model: gemmi.Model,
) -> tuple[gemmi.Model, list[dict[str, str | int]]]:
    """New model whose chains are the unbroken backbone segments of ``model``."""
    names = iter(
        [chr(c) for c in range(ord("A"), ord("Z") + 1)]
        + [chr(c) for c in range(ord("a"), ord("z") + 1)]
        + [str(d) for d in range(10)]
    )
    split = gemmi.Model("1")
    segments: list[dict[str, str | int]] = []
    for chain in model:
        residues = [r for r in chain if r.find_atom("N", "*") and r.find_atom("C", "*")]
        if not residues:
            continue
        start = 0
        for k in range(1, len(residues) + 1):
            broken = k == len(residues) or (
                residues[k - 1]["C"][0].pos.dist(residues[k]["N"][0].pos)
                > PEPTIDE_BOND_MAX
            )
            if not broken:
                continue
            if k - start < MIN_SEGMENT:
                start = k
                continue
            segment = gemmi.Chain(next(names))
            for residue in residues[start:k]:
                segment.add_residue(residue)
            split.add_chain(segment)
            segments.append(
                {
                    "chain": segment.name,
                    "auth_chain": chain.name,
                    "first_seqid": residues[start].seqid.num,
                    "last_seqid": residues[k - 1].seqid.num,
                }
            )
            start = k
    return split, segments


def backbone_waters(structure: gemmi.Structure, model: gemmi.Model) -> gemmi.Chain:
    """Waters H-bonding the backbone, without clashes: taken by occupancy (then B),
    each kept only if its O is >= ``WATER_CLASH`` A from every protein heavy atom
    and every water kept before it."""
    atoms = [atom for chain in model for residue in chain for atom in residue]
    backbone = np.array([a.pos.tolist() for a in atoms if a.name in ("N", "O")])
    heavy = np.array([a.pos.tolist() for a in atoms])
    candidates = []
    for chain in structure[0]:
        for residue in chain:
            if not residue.is_water():
                continue
            oxygen = residue.find_atom("O", "*")
            if oxygen is None:
                raise ValueError(f"Water {residue} without O")
            position = np.array(oxygen.pos.tolist())
            if (
                np.min(np.linalg.norm(backbone - position, axis=1))
                <= BACKBONE_WATER_MAX
            ):
                candidates.append((-oxygen.occ, oxygen.b_iso, residue.seqid, oxygen))
    candidates.sort(key=lambda c: (c[0], c[1]))
    waters = gemmi.Chain("W")
    kept: list[np.ndarray] = []
    for _, _, seqid, oxygen in candidates:
        position = np.array(oxygen.pos.tolist())
        others = np.concatenate([heavy, np.array(kept).reshape(-1, 3)])
        if np.min(np.linalg.norm(others - position, axis=1)) < WATER_CLASH:
            continue
        water = gemmi.Residue()
        water.name, water.seqid = "HOH", seqid
        water.add_atom(oxygen)
        waters.add_residue(water)
        kept.append(position)
    return waters


# entries whose deposited residue code names the wrong stereoisomer
RESIDUE_RENAMES = {
    # "(Pro-Pro-Gly)4-(Pro-alloHyp-Gly)-(Pro-Pro-Gly)4": alloHyp is (4S), deposited as HYP
    "1X1K": {"HYP": "HZP"},
}


def keep_substituent_conformers(structure: gemmi.Structure) -> None:
    """For substituted prolines whose substituent is modelled only in some
    conformers, keep the most occupied of those (other residues keep altloc A)."""
    for chain in structure[0]:
        for residue in chain:
            spec = SUBSTITUTED_PROLINES.get(residue.name)
            if spec is None:
                continue
            carriers = [a for a in residue if a.name == spec.atom and a.altloc != "\0"]
            if not carriers:
                continue
            keep = max(carriers, key=lambda a: a.occ).altloc
            for k in reversed(range(len(residue))):
                if residue[k].altloc not in ("\0", keep):
                    del residue[k]
            for atom in residue:
                atom.altloc = "\0"


def strip_substituents(
    model: gemmi.Model, renames: dict[str, str]
) -> list[dict[str, object]]:
    """Turn substituted prolines into Pro, returning their deposited substituents."""
    records: list[dict[str, object]] = []
    for chain in model:
        for residue in chain:
            residue.name = renames.get(residue.name, residue.name)
            spec = SUBSTITUTED_PROLINES.get(residue.name)
            if spec is None:
                continue
            for old, new in spec.renames:
                atom = residue.find_atom(old, "*")
                if atom is None:
                    raise ValueError(f"{residue.name} {residue.seqid}: no atom {old}")
                atom.name = new
            index = [k for k, a in enumerate(residue) if a.name == spec.atom]
            if len(index) != 1:
                raise ValueError(f"{residue.name} {residue.seqid}: no {spec.atom}")
            substituent = residue[index[0]]
            records.append(
                {
                    "chain": chain.name,
                    "resseq": residue.seqid.num,
                    "icode": residue.seqid.icode.strip(),
                    "resname": residue.name,
                    "carrier": spec.carrier,
                    "atom": spec.atom,
                    "element": substituent.element.name,
                    "configuration": spec.configuration,
                    "position": substituent.pos.tolist(),
                }
            )
            del residue[index[0]]
            residue.name = "PRO"
    return records


def relax_added_atoms(
    system: openmm.System,
    topology: app.Topology,
    positions: unit.Quantity,
    deposited: set[tuple[str, str, str]],
) -> unit.Quantity:
    """Amber14 minimization of the hydrogens and of the heavy atoms PDBFixer added
    (e.g. OXT, missing side-chain atoms); deposited heavy atoms fixed (mass 0)."""
    for atom in topology.atoms():
        key = (atom.residue.chain.id, atom.residue.id, atom.name)
        if atom.element.symbol != "H" and key in deposited:
            system.setParticleMass(atom.index, 0.0)
    context = openmm.Context(
        system,
        LangevinIntegrator(300.0, 1.0, 0.001),
        openmm.Platform.getPlatformByName("CPU"),
    )
    context.setPositions(positions)
    LocalEnergyMinimizer.minimize(context, 1.0, 2000)
    return context.getState(getPositions=True).getPositions()


def prepare(cif: Path, out: Path) -> dict[str, object]:
    entry = cif.name.split(".")[0]
    structure = gemmi.read_structure(str(cif))
    structure.setup_entities()
    keep_substituent_conformers(structure)
    structure.remove_alternative_conformations()
    structure.remove_hydrogens()
    while len(structure) > 1:
        del structure[1]
    protein = gemmi.Model("1")
    for chain in structure[0]:
        polymer = chain.get_polymer()
        if polymer.check_polymer_type() not in (
            gemmi.PolymerType.PeptideL,
            gemmi.PolymerType.PeptideD,
        ):
            continue
        kept = gemmi.Chain(chain.name)
        for residue in polymer:
            kept.add_residue(residue)
        protein.add_chain(kept)
    split, segments = split_at_breaks(protein)
    split.add_chain(backbone_waters(structure, split))
    substituents = strip_substituents(split, RESIDUE_RENAMES.get(entry, {}))
    clean = gemmi.Structure()
    clean.cell, clean.spacegroup_hm = structure.cell, structure.spacegroup_hm
    clean.add_model(split)
    clean.setup_entities()
    clean.connections.clear()

    deposited = {
        (chain.name, str(residue.seqid.num), atom.name)
        for chain in clean[0]
        for residue in chain
        for atom in residue
    }
    fixer = PDBFixer(pdbfile=io.StringIO(clean.make_pdb_string()))
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)

    elements = {atom.element.symbol for atom in fixer.topology.atoms()}
    if not elements <= ALLOWED_ELEMENTS:
        raise ValueError(f"{entry}: elements {sorted(elements - ALLOWED_ELEMENTS)}")
    forcefield = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    system = forcefield.createSystem(
        fixer.topology, nonbondedMethod=app.NoCutoff, rigidWater=False
    )
    nonbonded = next(f for f in system.getForces() if isinstance(f, NonbondedForce))
    charge = sum(
        nonbonded.getParticleParameters(k)[0]._value
        for k in range(system.getNumParticles())
    )
    if abs(charge - round(charge)) > 1e-3:
        raise ValueError(f"{entry}: non-integer total charge {charge}")
    positions = relax_added_atoms(system, fixer.topology, fixer.positions, deposited)
    xyz = np.array(positions.value_in_unit(unit.angstrom))
    close = cKDTree(xyz).query_pairs(MIN_DISTANCE, output_type="ndarray")
    if len(close):
        names = [
            f"{a.residue.name}{a.residue.id}:{a.name}" for a in fixer.topology.atoms()
        ]
        raise ValueError(
            f"{entry}: {len(close)} atom pairs closer than {MIN_DISTANCE} A,"
            f" e.g. {names[close[0][0]]} {names[close[0][1]]}"
        )

    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{entry}.pdb").open("w") as handle:
        app.PDBFile.writeFile(fixer.topology, positions, handle, keepIds=True)
    record: dict[str, object] = {
        "entry": entry,
        "total_charge": round(charge),
        "n_atoms": fixer.topology.getNumAtoms(),
        "n_residues": sum(1 for r in fixer.topology.residues() if r.name != "HOH"),
        "n_waters": sum(1 for r in fixer.topology.residues() if r.name == "HOH"),
        "segments": segments,
        "substituents": substituents,
    }
    (out / f"{entry}.json").write_text(json.dumps(record, indent=1))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cif", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for cif in args.cif:
        record = prepare(cif, args.out)
        print(
            f"{record['entry']}: {record['n_atoms']} atoms, {record['n_residues']}"
            f" residues, {record['n_waters']} waters, charge {record['total_charge']},"
            f" {len(record['segments'])} segments"  # type: ignore[arg-type]
        )


if __name__ == "__main__":
    main()
