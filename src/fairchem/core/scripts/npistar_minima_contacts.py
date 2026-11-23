"""MIQA of the acyl X(i-1)...C'(i) contact in optimized N-acyl amino acid minima.

Reads the ``*.extxyz`` minima of ``npistar_optimize_conformers.py`` (backbone indices,
total charge, isomer, pucker and UMA energy in ``atoms.info``) and writes one row per
minimum: geometry of the contact (d, theta), E_inter, V_cl and V_xc of the atom pair
X(i-1)...C'(i), the same terms summed between the donor and acceptor units of
``UNITS`` with the units' net charges and monopole energy, and the MIQA charges of the
contact atoms. Pairs beyond the 6 A graph get the point-charge tail
(``MIQAPrediction.pair_terms``). Energies in kcal/mol.

Units (analogues of ``npistar_protein_contacts.GROUP_DEFINITIONS``; QTAIM C=X groups
carry a net charge):
- group: acyl C=X / C-terminal C=X;
- amide: acyl X=C-N with the N substituent that is not CA (H, Pro CD with its H,
  N-methyl) / C-terminal C(=X)-Y with the H on Y (acid OH, amide NH);
- plane: amide plus the CA analogues, the acyl methyl with its H / the carbon
  substituents of Y with their H (ester or amide methyls).

``--solvated`` reads the droplet snapshots of ``npistar_solvated_md.py`` (solute
first, ``n_solute`` in ``atoms.info``) and adds the summed V_xc of the acyl X and the
C-terminal X with all water atoms (the water H-bonds to the two carbonyls).
``--strip-solvent`` predicts the solute of those snapshots alone (same geometry, no
water). ``--info-columns`` copies further ``atoms.info`` keys into the CSV.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from ase.io import read

from fairchem.core.calculate.carbonyl_contacts import angle_deg, covalent_bonds
from fairchem.core.calculate.iqa_pipeline import (
    MIQAPipeline,
    MIQAPrediction,
    fragment_interaction,
)
from fairchem.core.calculate.paper_models import CHARGE_RUNS, paper_checkpoints

KCAL_PER_EV = 23.060548
UNITS = ("group", "amide", "plane")
UNIT_COLUMNS = ("e_inter", "v_cl", "v_xc", "q_donor", "q_acceptor", "monopole")


def substituents(
    bonds: np.ndarray, numbers: np.ndarray, atom: int, exclude: set[int]
) -> list[int]:
    """Neighbours of ``atom`` outside ``exclude``, heavy ones with their hydrogens."""
    out: list[int] = []
    for nb in np.flatnonzero(bonds[atom]):
        if nb in exclude:
            continue
        out.append(int(nb))
        if numbers[nb] > 1:
            out += [int(h) for h in np.flatnonzero(bonds[nb]) if numbers[h] == 1]
    return out


def contact_units(
    info: dict[str, str | int | float], bonds: np.ndarray, numbers: np.ndarray
) -> dict[str, tuple[list[int], list[int]]]:
    """Donor and acceptor atoms of each of ``UNITS`` from the backbone indices."""
    methyl, acyl_c, acyl_x, n, ca, c, x = (
        int(info[k])
        for k in ("methyl", "acyl_c", "acyl_x", "n", "ca", "cterm_c", "cterm_x")
    )
    ys = [k for k in np.flatnonzero(bonds[c]) if numbers[k] > 1 and k not in (ca, x)]
    if len(ys) != 1:
        raise ValueError(f"{info['name']}: C-terminal C has heavy neighbours {ys}")
    y = int(ys[0])
    donor_amide = [acyl_c, acyl_x, n] + substituents(bonds, numbers, n, {acyl_c, ca})
    y_h = [int(h) for h in np.flatnonzero(bonds[y]) if numbers[h] == 1]
    acceptor_amide = [c, x, y] + y_h
    return {
        "group": ([acyl_c, acyl_x], [c, x]),
        "amide": (donor_amide, acceptor_amide),
        "plane": (
            donor_amide + [methyl] + substituents(bonds, numbers, methyl, {acyl_c}),
            acceptor_amide
            + [k for k in substituents(bonds, numbers, y, {c}) if k not in y_h],
        ),
    }


def solvent_v_xc(pred: MIQAPrediction, atom: int, n_solute: int) -> float:
    """Summed V_xc (eV) of ``atom`` with every atom from index ``n_solute`` on."""
    i, j = pred.pairs[:, 0], pred.pairs[:, 1]
    mask = ((i == atom) & (j >= n_solute)) | ((j == atom) & (i >= n_solute))
    return float(pred.v_xc[mask].sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--minima", type=Path, nargs="+", required=True)
    parser.add_argument("--charge-model", choices=list(CHARGE_RUNS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--solvated", action="store_true")
    parser.add_argument("--strip-solvent", action="store_true")
    parser.add_argument("--info-columns", nargs="*", default=[])
    args = parser.parse_args()
    if args.solvated and args.strip_solvent:
        parser.error("--solvated and --strip-solvent exclude each other")

    pipeline = MIQAPipeline(paper_checkpoints(args.charge_model), args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["name", "minimum", "isomer", "pucker", "energy_ev", "d", "theta"]
            + ["e_inter", "v_cl", "v_xc"]
            + [f"{u}_{t}" for u in UNITS for t in UNIT_COLUMNS]
            + ["q_acyl_x", "q_cterm_c"]
            + (["solvent_v_xc_acyl_x", "solvent_v_xc_cterm_x"] if args.solvated else [])
            + args.info_columns
        )
        for path in args.minima:
            for k, frame in enumerate(read(path, index=":")):
                info = frame.info
                atoms = frame[: int(info["n_solute"])] if args.strip_solvent else frame
                x, c = int(info["acyl_x"]), int(info["cterm_c"])
                pos = atoms.get_positions()
                n_solute = int(info["n_solute"]) if "n_solute" in info else len(atoms)
                numbers = atoms.numbers[:n_solute]
                bonds = covalent_bonds(numbers, pos[:n_solute])
                pred = pipeline.predict(atoms, int(info["charge"]))
                pair = np.array(pred.pair_terms(x, c))
                unit_values = []
                for donor, acceptor in contact_units(info, bonds, numbers).values():
                    f = fragment_interaction(pred, donor, acceptor)
                    unit_values += [
                        f.e_inter * KCAL_PER_EV,
                        f.v_cl * KCAL_PER_EV,
                        f.v_xc * KCAL_PER_EV,
                        f.charge_a,
                        f.charge_b,
                        f.monopole * KCAL_PER_EV,
                    ]
                writer.writerow(
                    [info["name"], k, info["isomer"], info["pucker"], info["energy_ev"]]
                    + [
                        float(np.linalg.norm(pos[x] - pos[c])),
                        angle_deg(pos[x], pos[c], pos[int(info["cterm_x"])]),
                    ]
                    + list(pair * KCAL_PER_EV)
                    + unit_values
                    + [pred.charges[x], pred.charges[c]]
                    + (
                        [
                            solvent_v_xc(pred, x, n_solute) * KCAL_PER_EV,
                            solvent_v_xc(pred, int(info["cterm_x"]), n_solute)
                            * KCAL_PER_EV,
                        ]
                        if args.solvated
                        else []
                    )
                    + [info[k] for k in args.info_columns]
                )
            handle.flush()


if __name__ == "__main__":
    main()
