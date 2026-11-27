"""Short UMA MD of N-acyl amino acid minima in an explicit water droplet.

For each (amide isomer, ring pucker) state of a molecule, the lowest minimum from
``npistar_optimize_conformers.py`` is placed in a droplet carved from an equilibrated
water box (every water whose O is within ``--shell`` A of a solute atom and that does
not clash with it). The waters are relaxed with the solute fixed, then the droplet is
run with Langevin dynamics (UMA-s-1p1 omol, closed shell, the solute's total charge).
A flat-bottom spherical wall on the water O keeps the droplet together.

Snapshots of the production part are written to ``<out>/<name>__<isomer>_<pucker>.extxyz``
with the solute first and the minimum's ``atoms.info`` (backbone indices, charge),
updated with the snapshot's isomer, pucker, omega, ``n_solute``, ``time_fs`` and UMA
energy, so ``npistar_minima_contacts.py`` reads them directly.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ase import Atoms, units
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.optimize import LBFGS

from fairchem.core import FAIRChemCalculator
from fairchem.core.calculate.carbonyl_contacts import dihedral_deg, ring_pucker
from fairchem.core.calculate.paper_models import uma_unit

CLASH_HEAVY = 2.6
CLASH_HYDROGEN = 1.9
WALL_MARGIN = 1.0
WALL_K = 5.0


class DropletWall:
    """Flat-bottom harmonic wall on the water O beyond ``radius`` from the solute
    centroid (energy 0.5 k (r - radius)^2 in eV, A)."""

    def __init__(self, oxygens: list[int], n_solute: int, radius: float, k: float):
        self.oxygens = np.array(oxygens)
        self.n_solute = n_solute
        self.radius = radius
        self.k = k

    def _excess(self, atoms: Atoms) -> tuple[np.ndarray, np.ndarray]:
        positions = atoms.get_positions()
        offset = positions[self.oxygens] - positions[: self.n_solute].mean(axis=0)
        r = np.linalg.norm(offset, axis=1)
        return np.maximum(r - self.radius, 0.0), offset / r[:, None]

    def adjust_positions(self, atoms: Atoms, new: np.ndarray) -> None:
        pass

    def adjust_forces(self, atoms: Atoms, forces: np.ndarray) -> None:
        excess, direction = self._excess(atoms)
        forces[self.oxygens] -= self.k * excess[:, None] * direction

    def adjust_potential_energy(self, atoms: Atoms) -> float:
        excess, _ = self._excess(atoms)
        return float(0.5 * self.k * np.sum(excess**2))

    def get_removed_dof(self, atoms: Atoms) -> int:
        return 0

    def todict(self) -> dict[str, object]:
        return {
            "name": "DropletWall",
            "kwargs": {
                "oxygens": self.oxygens.tolist(),
                "n_solute": self.n_solute,
                "radius": self.radius,
                "k": self.k,
            },
        }


def solvate(solute: Atoms, box: Atoms, shell: float) -> tuple[Atoms, list[int]]:
    """Solute followed by the box waters (O, H, H) within ``shell`` A of it."""
    if box.get_chemical_symbols()[:3] != ["O", "H", "H"] or len(box) % 3:
        raise ValueError("Water box must be ordered O, H, H per molecule")
    cell = box.cell.lengths()
    lo = solute.positions.min(axis=0) - shell - 3.0
    hi = solute.positions.max(axis=0) + shell + 3.0
    shifts = [
        np.array([i, j, k]) * cell
        for i in range(int(np.floor(lo[0] / cell[0])), int(np.ceil(hi[0] / cell[0])))
        for j in range(int(np.floor(lo[1] / cell[1])), int(np.ceil(hi[1] / cell[1])))
        for k in range(int(np.floor(lo[2] / cell[2])), int(np.ceil(hi[2] / cell[2])))
    ]
    waters = np.concatenate([box.positions + s for s in shifts]).reshape(-1, 3, 3)
    heavy = solute.positions[solute.numbers > 1]
    hydrogen = solute.positions[solute.numbers == 1]
    oxygen = waters[:, 0]
    d_all = np.linalg.norm(oxygen[:, None] - solute.positions[None], axis=-1).min(1)
    d_heavy = np.linalg.norm(waters[:, :, None] - heavy[None, None], axis=-1).min(
        (1, 2)
    )
    d_h = np.linalg.norm(waters[:, :, None] - hydrogen[None, None], axis=-1).min((1, 2))
    keep = (d_all <= shell) & (d_heavy >= CLASH_HEAVY) & (d_h >= CLASH_HYDROGEN)
    kept = waters[keep].reshape(-1, 3)
    n = len(solute)
    droplet = Atoms(
        np.concatenate([solute.numbers, np.tile([8, 1, 1], int(keep.sum()))]),
        positions=np.concatenate([solute.positions, kept]),
    )
    return droplet, list(range(n, len(droplet), 3))


def lowest_states(minima: list[Atoms]) -> list[Atoms]:
    """Lowest-energy minimum of each (isomer, pucker) state."""
    best: dict[tuple[str, str], Atoms] = {}
    for m in minima:
        key = (str(m.info["isomer"]), str(m.info["pucker"]))
        if key not in best or m.info["energy_ev"] < best[key].info["energy_ev"]:
            best[key] = m
    return [best[k] for k in sorted(best)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--minima", type=Path, required=True)
    parser.add_argument("--water-box", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shell", type=float, default=6.0)
    parser.add_argument("--timestep-fs", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=298.15)
    parser.add_argument("--friction-per-fs", type=float, default=0.01)
    parser.add_argument("--relax-steps", type=int, default=100)
    parser.add_argument("--equil-steps", type=int, default=400)
    parser.add_argument("--prod-steps", type=int, default=600)
    parser.add_argument("--sample-every", type=int, default=100)
    parser.add_argument(
        "--merge-mole",
        action="store_true",
        help="merge UMA's experts for the fixed droplet composition (reloaded per state)",
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--states", nargs="*", help="run only these states, as <isomer>_<pucker>"
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    box = read(args.water_box)
    args.out.mkdir(parents=True, exist_ok=True)
    states = lowest_states(read(args.minima, index=":"))
    if args.states is not None:
        available = {f"{m.info['isomer']}_{m.info['pucker']}": m for m in states}
        missing = set(args.states) - set(available)
        if missing:
            raise ValueError(f"{args.minima.name}: no states {sorted(missing)}")
        states = [available[k] for k in args.states]
    for minimum in states:
        info = dict(minimum.info)
        n_solute = len(minimum)
        atoms, oxygens = solvate(minimum, box, args.shell)
        centroid = atoms.positions[:n_solute].mean(axis=0)
        radius = float(
            np.linalg.norm(atoms.positions[oxygens] - centroid, axis=1).max()
        )
        atoms.info.update(charge=int(info["charge"]), spin=1)
        unit = uma_unit(args.merge_mole, args.device)
        atoms.calc = FAIRChemCalculator(unit, task_name="omol")
        atoms.set_constraint(FixAtoms(indices=list(range(n_solute))))
        LBFGS(atoms, logfile=None).run(fmax=0.1, steps=args.relax_steps)
        atoms.set_constraint(
            DropletWall(oxygens, n_solute, radius + WALL_MARGIN, WALL_K)
        )
        rng = np.random.default_rng(args.seed)
        MaxwellBoltzmannDistribution(atoms, temperature_K=args.temperature, rng=rng)
        dyn = Langevin(
            atoms,
            timestep=args.timestep_fs * units.fs,
            temperature_K=args.temperature,
            friction=args.friction_per_fs / units.fs,
            rng=rng,
        )
        dyn.run(args.equil_steps)
        snapshots: list[Atoms] = []
        idx = {k: int(info[k]) for k in ("methyl", "acyl_c", "n", "ca", "cterm_c")}
        for step in range(args.sample_every, args.prod_steps + 1, args.sample_every):
            dyn.run(args.sample_every)
            pos = atoms.get_positions()
            omega = dihedral_deg(
                *pos[[idx["methyl"], idx["acyl_c"], idx["n"], idx["ca"]]]
            )
            snapshot = Atoms(atoms.numbers, positions=pos)
            snapshot.info = {
                **info,
                "start_isomer": info["isomer"],
                "start_pucker": info["pucker"],
                "isomer": "trans" if abs(omega) > 90 else "cis",
                "pucker": ring_pucker(
                    atoms.numbers, pos, idx["n"], idx["ca"], idx["cterm_c"]
                ),
                "omega": omega,
                "energy_ev": float(atoms.get_potential_energy(apply_constraint=False)),
                "n_solute": n_solute,
                "n_waters": len(oxygens),
                "time_fs": (args.equil_steps + step) * args.timestep_fs,
                "temperature_k": float(atoms.get_temperature()),
            }
            snapshots.append(snapshot)
        name = f"{info['name']}__{info['isomer']}_{info['pucker']}"
        write(args.out / f"{name}.extxyz", snapshots)
        print(
            f"{name}: {len(oxygens)} waters, {len(atoms)} atoms,"
            f" T(last) {snapshots[-1].info['temperature_k']:.0f} K,"
            f" puckers {[s.info['pucker'] for s in snapshots]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
