"""UMA-optimize starting conformers and keep the unique minima per amide isomer and pucker.

Reads one ``<name>.extxyz`` written by ``npistar_build_conformers.py``, optimizes
every frame with UMA-s-1p1 (omol task, closed shell, the frame's total charge) and
writes ``<out>/<name>.extxyz`` with the unique minima, labelled by the acyl amide
isomer (trans if |CH3-C-N-CA| > 90 deg) and, for five-membered rings, the pucker
(chi1 = N-CA-CB-CG > 0: CG-endo, < 0: CG-exo). Frames whose covalent bonding
changed during the optimization are dropped and counted. Energies in eV.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.optimize import LBFGS

from fairchem.core import FAIRChemCalculator, pretrained_mlip
from fairchem.core.calculate.carbonyl_contacts import covalent_bonds, ring_pucker
from fairchem.core.calculate.iqa_pipeline import KCAL_PER_EV

DUPLICATE_KCAL = 0.02
BACKBONE_KEYS = ("methyl", "acyl_c", "acyl_x", "n", "ca", "cterm_c", "cterm_x")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fmax", type=float, default=0.01)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    unit = pretrained_mlip.get_predict_unit("uma-s-1p1", device=args.device)
    frames = read(args.start, index=":")
    minima: list[Atoms] = []
    n_changed = 0
    for frame in frames:
        reference_bonds = covalent_bonds(
            frame.get_atomic_numbers(), frame.get_positions()
        )
        atoms = frame.copy()
        atoms.info = dict(frame.info)
        atoms.info["spin"] = 1
        atoms.info["charge"] = int(frame.info["charge"])
        atoms.calc = FAIRChemCalculator(unit, task_name="omol")
        opt = LBFGS(atoms, logfile=None)
        converged = opt.run(fmax=args.fmax, steps=args.steps)
        if not converged:
            raise RuntimeError(
                f"{args.start.name} conf {frame.info['conf']} did not converge"
            )
        bonds = covalent_bonds(atoms.get_atomic_numbers(), atoms.get_positions())
        if not np.array_equal(bonds, reference_bonds):
            n_changed += 1
            continue
        idx = {k: int(frame.info[k]) for k in BACKBONE_KEYS}
        omega = atoms.get_dihedral(idx["methyl"], idx["acyl_c"], idx["n"], idx["ca"])
        omega = (omega + 180.0) % 360.0 - 180.0
        energy = float(atoms.get_potential_energy())
        result = Atoms(atoms.get_atomic_numbers(), positions=atoms.get_positions())
        result.info = {
            **{k: frame.info[k] for k in ("name", "charge", *BACKBONE_KEYS)},
            "isomer": "trans" if abs(omega) > 90 else "cis",
            "pucker": ring_pucker(
                atoms.get_atomic_numbers(),
                atoms.get_positions(),
                idx["n"],
                idx["ca"],
                idx["cterm_c"],
            ),
            "omega": omega,
            "energy_ev": energy,
        }
        duplicate = any(
            m.info["isomer"] == result.info["isomer"]
            and m.info["pucker"] == result.info["pucker"]
            and abs(m.info["energy_ev"] - energy) * KCAL_PER_EV < DUPLICATE_KCAL
            for m in minima
        )
        if not duplicate:
            minima.append(result)

    minima.sort(key=lambda m: m.info["energy_ev"])
    args.out.mkdir(parents=True, exist_ok=True)
    name = args.start.stem
    write(args.out / f"{name}.extxyz", minima)
    with (args.out / f"{name}.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "minimum", "isomer", "pucker", "omega", "energy_ev"])
        for k, m in enumerate(minima):
            writer.writerow(
                [
                    name,
                    k,
                    m.info["isomer"],
                    m.info["pucker"],
                    m.info["omega"],
                    m.info["energy_ev"],
                ]
            )
    print(
        f"{name}: {len(frames)} frames, {n_changed} changed bonding, {len(minima)} minima"
    )


if __name__ == "__main__":
    main()
