"""Carbonyl and thiocarbonyl groups and X(i)...C(j)=X(j) contacts, the n->pi* geometry.

A (thio)carbonyl is C=X, X in {O, S}, with d(C,X) below ``CX_BOND_MAX[X]`` and X
covalently bonded to no other heavy atom. A contact pairs the chalcogen of one group
(donor) with the carbon of another (acceptor); theta is the X(i)...C(j)=X(j) angle
(Burgi-Dunitz ~95-125 deg). ``bonds_apart`` is the shortest path between X(i) and
C(j) in the covalent bond graph (the backbone O(i-1)...C'(i) is 4 bonds apart,
O=C-N-CA-C'), or -1 if they are in different molecules.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase.data import covalent_radii

CX_BOND_MAX = {8: 1.30, 16: 1.75}
COVALENT_SCALE = 1.2


@dataclass(frozen=True)
class CarbonylContact:
    donor_c: int
    donor_x: int
    acceptor_c: int
    acceptor_x: int
    distance: float
    theta: float
    bonds_apart: int


def covalent_bonds(numbers: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """(N, N) bool: closer than 1.2 x the sum of the covalent radii."""
    dist = np.linalg.norm(positions[:, None] - positions[None], axis=-1)
    radii = covalent_radii[numbers]
    bonded = dist < COVALENT_SCALE * (radii[:, None] + radii[None])
    np.fill_diagonal(bonded, False)
    return bonded


def carbonyls(numbers: np.ndarray, positions: np.ndarray) -> list[tuple[int, int]]:
    """(C, X) index pairs of carbonyl (X = O) and thiocarbonyl (X = S) groups."""
    bonded = covalent_bonds(numbers, positions)
    groups = []
    for x in np.flatnonzero(np.isin(numbers, list(CX_BOND_MAX))):
        heavy = np.flatnonzero(bonded[x] & (numbers > 1))
        if len(heavy) != 1 or numbers[heavy[0]] != 6:
            continue
        if np.linalg.norm(positions[x] - positions[heavy[0]]) < CX_BOND_MAX[numbers[x]]:
            groups.append((int(heavy[0]), int(x)))
    return groups


def bond_graph_distances(numbers: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Shortest bond-path lengths between all atoms (-1 if not connected)."""
    bonded = covalent_bonds(numbers, positions)
    n = len(numbers)
    hops = np.full((n, n), -1, dtype=int)
    for start in range(n):
        hops[start, start] = 0
        frontier = [start]
        while frontier:
            nxt = []
            for atom in frontier:
                for neighbor in np.flatnonzero(bonded[atom]):
                    if hops[start, neighbor] < 0:
                        hops[start, neighbor] = hops[start, atom] + 1
                        nxt.append(int(neighbor))
            frontier = nxt
    return hops


def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle a-b-c in degrees."""
    u, v = a - b, c - b
    cosine = np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def dihedral_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    """Dihedral a-b-c-d in degrees, in (-180, 180]."""
    b0, b1, b2 = a - b, c - b, d - c
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def pucker_from_chi1(chi1: float) -> str:
    """Proline-type ring pucker from chi1 = N-CA-CB-CG: positive is CG-endo."""
    return "endo" if chi1 > 0 else "exo"


def ring_pucker(
    numbers: np.ndarray, positions: np.ndarray, n: int, ca: int, cterm_c: int
) -> str:
    """'endo'/'exo' for a five-membered N-CA ring (chi1 = N-CA-CB-CG > 0: CG-endo),
    'none' if N and CA are not in one."""
    bonded = covalent_bonds(numbers, positions)
    heavy = numbers > 1
    n_neighbors = set(np.flatnonzero(bonded[n] & heavy).tolist())
    for cb in np.flatnonzero(bonded[ca] & heavy):
        if cb in (n, cterm_c):
            continue
        for cg in np.flatnonzero(bonded[cb] & heavy):
            if cg == ca:
                continue
            for cd in np.flatnonzero(bonded[cg] & heavy):
                if cd not in (cb, ca) and cd in n_neighbors:
                    return pucker_from_chi1(dihedral_deg(*positions[[n, ca, cb, cg]]))
    return "none"


def carbonyl_contacts(
    numbers: np.ndarray, positions: np.ndarray, max_distance: float
) -> list[CarbonylContact]:
    """All X(i)...C(j) pairs of distinct (thio)carbonyls closer than ``max_distance``."""
    groups = carbonyls(numbers, positions)
    if not groups:
        return []
    hops = bond_graph_distances(numbers, positions)
    contacts = []
    for cx, ox in groups:
        for cy, oy in groups:
            if cx == cy:
                continue
            distance = float(np.linalg.norm(positions[ox] - positions[cy]))
            if distance >= max_distance:
                continue
            contacts.append(
                CarbonylContact(
                    donor_c=cx,
                    donor_x=ox,
                    acceptor_c=cy,
                    acceptor_x=oy,
                    distance=distance,
                    theta=angle_deg(positions[ox], positions[cy], positions[oy]),
                    bonds_apart=int(hops[ox, cy]),
                )
            )
    return contacts
