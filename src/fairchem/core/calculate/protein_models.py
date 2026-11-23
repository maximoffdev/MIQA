"""PDB I/O and proline-ring geometry for the prepared protein and collagen models.

Proline-type rings (N, CA, CB, CG, CD) carry at most one heavy substituent on CB or
CG (Hyp, Flp, Clp and their 4S / 3-hydroxy isomers). The helpers rebuild ring
hydrogens and substituents with ideal sp3 geometry, set the CG pucker, and check the
CIP configuration of a substituted ring carbon.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypedDict

import numpy as np

from fairchem.core.calculate.carbonyl_contacts import dihedral_deg, pucker_from_chi1

if TYPE_CHECKING:
    from pathlib import Path

BOND_LENGTH = {"H": 1.09, "O": 1.42, "F": 1.39, "Cl": 1.79}
HYDROXYL_OH = 0.97
CC_BOND = 1.53
ENVELOPE_ANGLE = np.radians(40.0)
TETRAHEDRAL_HALF_ANGLE = np.radians(109.47 / 2)
RING = ("N", "CA", "CB", "CG", "CD")
SUBSTITUENT_NAME = {"O": "O", "F": "F", "Cl": "CL"}
# heavier ring neighbour first: CIP priority of the two ring neighbours of a carrier
RING_NEIGHBORS = {"CB": ("CA", "CG"), "CG": ("CD", "CB")}


@dataclass(frozen=True)
class PDBAtom:
    name: str
    resname: str
    chain: str
    resseq: int
    icode: str
    element: str
    position: np.ndarray


def read_pdb(path: Path) -> list[PDBAtom]:
    atoms = [
        PDBAtom(
            name=line[12:16].strip(),
            resname=line[17:20].strip(),
            chain=line[21],
            resseq=int(line[22:26]),
            icode=line[26].strip(),
            element=line[76:78].strip().capitalize(),
            position=np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            ),
        )
        for line in path.read_text().splitlines()
        if line.startswith(("ATOM", "HETATM"))
    ]
    if not atoms:
        raise ValueError(f"No atoms in {path}")
    return atoms


def write_pdb(atoms: list[PDBAtom], path: Path) -> None:
    lines = []
    for serial, a in enumerate(atoms, start=1):
        if len(a.name) > 4 or len(a.resname) > 3:
            raise ValueError(f"PDB field too long: {a}")
        name = f" {a.name:<3s}" if len(a.name) < 4 and len(a.element) == 1 else a.name
        x, y, z = a.position
        lines.append(
            f"ATOM  {serial % 100000:5d} {name:<4s} {a.resname:>3s} {a.chain}"
            f"{a.resseq:4d}{a.icode or ' ':1s}   {x:8.3f}{y:8.3f}{z:8.3f}"
            f"{1.0:6.2f}{0.0:6.2f}          {a.element.upper():>2s}"
        )
    path.write_text("\n".join(lines + ["END", ""]))


def residues(atoms: list[PDBAtom]) -> list[dict[str, int]]:
    """Protein residues in file order as {atom name: index} (waters skipped)."""
    out: list[dict[str, int]] = []
    keys: list[tuple[str, int, str]] = []
    for k, atom in enumerate(atoms):
        if atom.resname == "HOH":
            continue
        key = (atom.chain, atom.resseq, atom.icode)
        if not keys or keys[-1] != key:
            keys.append(key)
            out.append({})
        if atom.name in out[-1]:
            raise ValueError(f"Duplicate atom name {atom.name} in residue {key}")
        out[-1][atom.name] = k
    return out


def is_proline_ring(residue: dict[str, int], positions: np.ndarray) -> bool:
    return all(n in residue for n in RING) and bool(
        np.linalg.norm(positions[residue["N"]] - positions[residue["CD"]]) < 1.7
    )


def proline_pucker(residue: dict[str, int], positions: np.ndarray) -> str:
    return pucker_from_chi1(
        dihedral_deg(*positions[[residue[n] for n in ("N", "CA", "CB", "CG")]])
    )


def tetrahedral_directions(
    center: np.ndarray, a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors of the two remaining sp3 bonds of ``center`` bonded to a and b."""
    u = (center - a) / np.linalg.norm(center - a) + (center - b) / np.linalg.norm(
        center - b
    )
    u /= np.linalg.norm(u)
    w = np.cross(a - center, b - center)
    w /= np.linalg.norm(w)
    cos, sin = np.cos(TETRAHEDRAL_HALF_ANGLE), np.sin(TETRAHEDRAL_HALF_ANGLE)
    return cos * u + sin * w, cos * u - sin * w


def cip_configuration(
    center: np.ndarray, substituent: np.ndarray, high: np.ndarray, low: np.ndarray
) -> str:
    """R/S of a carbon with priorities substituent > high > low > H."""
    volume = np.dot(substituent - center, np.cross(high - center, low - center))
    return "R" if volume < 0 else "S"


def place_atom(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    bond: float,
    angle: float,
    torsion: float,
) -> np.ndarray:
    """Position d with |cd| = bond, angle bcd and torsion abcd (degrees)."""
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    angle, torsion = np.radians(angle), np.radians(torsion)
    local = np.array(
        [
            -np.cos(angle),
            np.sin(angle) * np.cos(torsion),
            np.sin(angle) * np.sin(torsion),
        ]
    )
    return c + bond * (local[0] * bc + local[1] * m + local[2] * n)


def hydroxyl_hydrogen(
    reference: np.ndarray,
    carbon: np.ndarray,
    oxygen: np.ndarray,
    acceptors: np.ndarray,
    others: np.ndarray,
) -> np.ndarray:
    """Staggered O-H: towards the nearest acceptor O within 3.3 A of ``oxygen`` if
    there is one, else the rotamer farthest from ``others``."""
    candidates = [
        place_atom(reference, carbon, oxygen, HYDROXYL_OH, 108.5, t)
        for t in (60.0, 180.0, 300.0)
    ]
    near = acceptors[np.linalg.norm(acceptors - oxygen, axis=1) < 3.3]
    if len(near):
        target = near[np.argmin(np.linalg.norm(near - oxygen, axis=1))]
        return min(candidates, key=lambda h: float(np.linalg.norm(h - target)))
    return max(
        candidates, key=lambda h: float(np.linalg.norm(others - h, axis=1).min())
    )


def set_pucker(
    residue: dict[str, int], positions: np.ndarray, pucker: str
) -> np.ndarray:
    """Positions with CG at the ideal envelope position of ``pucker``: CC_BOND from
    CB and CD, ``ENVELOPE_ANGLE`` out of the plane of CB, CD and the N-CA midpoint.
    Ring substituents must be rebuilt afterwards."""
    cb, cd = positions[residue["CB"]], positions[residue["CD"]]
    middle = (positions[residue["N"]] + positions[residue["CA"]]) / 2
    centre = (cb + cd) / 2
    axis = (cd - cb) / np.linalg.norm(cd - cb)
    outward = centre - middle
    outward -= np.dot(outward, axis) * axis
    outward /= np.linalg.norm(outward)
    normal = np.cross(axis, outward)
    radius = np.sqrt(CC_BOND**2 - (np.linalg.norm(cd - cb) / 2) ** 2)
    out = positions.copy()
    for sign in (1.0, -1.0):
        angle = sign * ENVELOPE_ANGLE
        out[residue["CG"]] = centre + radius * (
            np.cos(angle) * outward + np.sin(angle) * normal
        )
        if proline_pucker(residue, out) == pucker:
            return out
    raise ValueError("Neither envelope position gives the requested pucker")


class SubstituentRecord(TypedDict):
    """Deposited ring substituent stripped by ``npistar_prepare_proteins.py``."""

    chain: str
    resseq: int
    icode: str
    resname: str
    carrier: str
    atom: str
    element: str
    configuration: str
    position: list[float]


@dataclass(frozen=True)
class RingSubstituent:
    """Heavy substituent on a proline ring carbon (``carrier`` is CB or CG)."""

    carrier: str
    element: str
    configuration: str


def rebuild_ring(
    template: list[PDBAtom],
    positions: np.ndarray,
    residue: dict[str, int],
    resname: str,
    substituent: RingSubstituent | None,
) -> list[PDBAtom]:
    """Atoms of a proline-type residue with fresh CB, CG and CD substituents (two H,
    or H plus ``substituent`` with its configuration, plus the hydroxyl H of an OH,
    staggered as far as possible from ``positions``)."""
    ring = {n: positions[residue[n]] for n in RING}
    first = template[residue["N"]]
    kept = [
        replace(template[k], resname=resname, position=positions[k])
        for name, k in residue.items()
        if name in ("N", "H", "H2", "H3", "CA", "HA", "C", "O", "OXT", "HXT") + RING
    ]
    added: list[PDBAtom] = []

    def atom(name: str, element: str, position: np.ndarray) -> PDBAtom:
        return replace(
            first, name=name, resname=resname, element=element, position=position
        )

    for carrier, (a, b) in (
        ("CB", ("CA", "CG")),
        ("CG", ("CB", "CD")),
        ("CD", ("CG", "N")),
    ):
        d1, d2 = tetrahedral_directions(ring[carrier], ring[a], ring[b])
        suffix = carrier[1]
        if substituent is None or substituent.carrier != carrier:
            added += [
                atom(f"H{suffix}2", "H", ring[carrier] + BOND_LENGTH["H"] * d1),
                atom(f"H{suffix}3", "H", ring[carrier] + BOND_LENGTH["H"] * d2),
            ]
            continue
        high, low = RING_NEIGHBORS[carrier]
        bond = BOND_LENGTH[substituent.element]
        x_dir, h_dir = next(
            (x, h)
            for x, h in ((d1, d2), (d2, d1))
            if cip_configuration(
                ring[carrier], ring[carrier] + x, ring[high], ring[low]
            )
            == substituent.configuration
        )
        x = ring[carrier] + bond * x_dir
        added += [
            atom(
                SUBSTITUENT_NAME[substituent.element] + suffix, substituent.element, x
            ),
            atom(f"H{suffix}", "H", ring[carrier] + BOND_LENGTH["H"] * h_dir),
        ]
        if substituent.element == "O":
            hydroxyl = hydroxyl_hydrogen(
                ring[low], ring[carrier], x, np.empty((0, 3)), positions
            )
            added.append(atom(f"HO{suffix}", "H", hydroxyl))
    return kept + added
